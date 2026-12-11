"""Offline evidence-injection and accounting checks; never contact a provider."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation.evidence_pilot import (
    CONTENT_PREFIX, POLICIES, StrictBudgetClient, analyze, evidence, messages_for, run,
)
from experiments.session_revalidation.live_pilot import hash_bytes
from experiments.session_revalidation.test_warning_ablation import SOURCE, SuccessfulFakeAPI
from experiments.session_revalidation.warning_ablation import load, tree_hashes, trial_name


CONFIG = Config('offline-test-key', 'https://test.invalid/v1', 'qwen3.8-max',
                False, 60, 24, 15, [])


class CacheReportingFakeAPI(SuccessfulFakeAPI):
    """Exercise real fixture tools while checking preparation before each request."""

    def __init__(self, root=None, change_usage=None):
        self.root = root
        self.change_usage = change_usage
        self.calls = 0

    def open(self, request, timeout):
        if self.root is not None:
            protocol = load(self.root / 'protocol.json')
            assert len(protocol['order']) == 12
            assert (self.root / 'prepared.json').is_file()
            for condition, policy, replicate in protocol['order']:
                trial = self.root / trial_name(condition, policy, replicate)
                for name in ('check.json', 'initial_messages.json',
                             'initial_workspace_sha256.json'):
                    assert (trial / name).is_file(), 'All trials must be prepared before API use'
        response = json.load(super().open(request, timeout))
        response['usage']['prompt_tokens_details'] = {'cached_tokens': 3}
        if self.change_usage is not None:
            self.change_usage(response['usage'])
        self.calls += 1
        return io.BytesIO(json.dumps(response).encode())


class EvidencePilotTests(unittest.TestCase):
    def copy_workspace(self, directory):
        workspace = Path(directory) / 'workspace'
        shutil.copytree(SOURCE / 'seed/workspace', workspace)
        return workspace

    def test_only_current_changed_body_is_injected_and_both_arms_collect_it(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.copy_workspace(directory)
            body = '{"scale":2.0,"offset":0.0,"note":"实测"}\n'.encode()
            (workspace / 'calibration.json').write_bytes(body)
            before = tree_hashes(workspace)
            checks = {policy: evidence(workspace, SOURCE / 'seed/observations.sqlite3', policy)
                      for policy in POLICIES}
            for policy, check in checks.items():
                self.assertEqual(check['policy'], policy)
                self.assertEqual(check['changed_paths'], ['calibration.json'])
                self.assertEqual(check['changed_content'], {'calibration.json': body.decode()})
                self.assertEqual(check['content_sha256'], {'calibration.json': hash_bytes(body)})
                self.assertEqual(check['content_bytes'], len(body))
                self.assertGreater(check['content_bytes'], len(body.decode()))
                self.assertEqual(check['read_bytes'], check['checker_read_bytes']
                                 + check['verification_read_bytes'] + check['content_bytes'])
            baseline, injected = checks['notice'], checks['notice_content']
            self.assertEqual(baseline['notice'], baseline['base_notice'])
            self.assertEqual(baseline['base_notice'], injected['base_notice'])
            for key in ('changed_paths', 'affected_ids', 'selected_paths', 'current_snapshots',
                        'changed_content', 'content_sha256', 'content_bytes', 'read_bytes'):
                self.assertEqual(baseline[key], injected[key])
            self.assertEqual(injected['notice'], baseline['notice'] + '\n' + CONTENT_PREFIX
                             + '\n' + json.dumps(injected['changed_content'], ensure_ascii=False,
                                                 sort_keys=True))
            self.assertEqual(tree_hashes(workspace), before)

    def test_unchanged_arms_have_identical_messages_and_keep_complete_history(self):
        prefix = load(SOURCE / 'seed/state.json')['messages']
        frozen = copy.deepcopy(prefix)
        messages = []
        for policy in POLICIES:
            check = evidence(SOURCE / 'seed/workspace', SOURCE / 'seed/observations.sqlite3', policy)
            self.assertEqual(check['changed_content'], {})
            self.assertEqual(check['content_bytes'], 0)
            resumed = messages_for(prefix, check)
            self.assertEqual(resumed[:-1], frozen)
            messages.append(resumed)
        self.assertEqual(messages[0], messages[1])
        self.assertEqual(prefix, frozen)

    def test_content_limit_is_utf8_bytes_and_neither_arm_silently_truncates(self):
        for policy in POLICIES:
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                workspace = self.copy_workspace(directory)
                body = '{"scale":2.0,"note":"测量"}'.encode()
                (workspace / 'calibration.json').write_bytes(body)
                check = evidence(workspace, SOURCE / 'seed/observations.sqlite3', policy,
                                 content_limit=len(body))
                self.assertEqual(check['changed_content']['calibration.json'].encode(), body)
                with self.assertRaises(ValueError):
                    evidence(workspace, SOURCE / 'seed/observations.sqlite3', policy,
                             content_limit=len(body) - 1)

    def test_unreadable_current_evidence_is_an_error_in_both_arms(self):
        for policy in POLICIES:
            for mode, expected in [('invalid_utf8', UnicodeDecodeError),
                                   ('missing', FileNotFoundError)]:
                with self.subTest(policy=policy, mode=mode), tempfile.TemporaryDirectory() as directory:
                    workspace = self.copy_workspace(directory)
                    target = workspace / 'calibration.json'
                    if mode == 'invalid_utf8':
                        target.write_bytes(b'\xff')
                    else:
                        target.unlink()
                    with self.assertRaises(expected):
                        evidence(workspace, SOURCE / 'seed/observations.sqlite3', policy)

    def test_file_mutation_during_body_read_is_rejected(self):
        original_read = Path.read_bytes
        for policy in POLICIES:
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                workspace = self.copy_workspace(directory)
                target = workspace / 'calibration.json'
                target.write_text('{"scale":2.0,"offset":0.0}')
                touched = []

                def concurrent_write(path):
                    body = original_read(path)
                    if path.resolve() == target.resolve() and not touched:
                        target.write_bytes(body + b' ')
                        touched.append(True)
                    return body

                with patch.object(Path, 'read_bytes', concurrent_write):
                    with self.assertRaises((ValueError, RuntimeError)):
                        evidence(workspace, SOURCE / 'seed/observations.sqlite3', policy)
                self.assertEqual(touched, [True])

    def test_provider_cache_accounting_must_be_present_and_valid(self):
        def missing(usage):
            del usage['prompt_tokens_details']

        mutations = [('missing', missing)] + [
            (repr(value), lambda usage, value=value:
             usage['prompt_tokens_details'].__setitem__('cached_tokens', value))
            for value in (True, -1, 11, 1.5, None)
        ]
        for label, mutate in mutations:
            with self.subTest(cache=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                trial = root / 'trial'
                trial.mkdir()
                fake = CacheReportingFakeAPI(change_usage=mutate)
                with patch('experiments.session_revalidation.live_pilot.load_config', return_value=CONFIG), \
                     patch('experiments.session_revalidation.live_pilot.build_opener', return_value=fake), \
                     contextlib.redirect_stdout(io.StringIO()):
                    client = StrictBudgetClient(root, 100_000)
                    with self.assertRaises(ValueError):
                        client.complete([{'role': 'user', 'content': 'continue'}], trial)
                self.assertEqual(fake.calls, 1)
                self.assertTrue((trial / 'responses.jsonl').is_file(), 'Retain invalid provider evidence')

    def test_preregistered_paired_run_and_raw_audit_without_network(self):
        original = tree_hashes(SOURCE / 'seed')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            fake = CacheReportingFakeAPI(root)
            with patch('experiments.session_revalidation.live_pilot.load_config', return_value=CONFIG), \
                 patch('experiments.session_revalidation.evidence_pilot.load_config', return_value=CONFIG), \
                 patch('experiments.session_revalidation.live_pilot.build_opener', return_value=fake), \
                 contextlib.redirect_stdout(io.StringIO()):
                run(SOURCE, root, 500_000)
            audit = analyze(root)
            self.assertEqual(audit['trials'], 12)
            self.assertEqual(audit['requests'], 72)
            self.assertEqual(audit['resume_tokens'], 1080)
            self.assertEqual(audit['cached_prompt_tokens_included_in_total'], 216)
            self.assertEqual(fake.calls, 72)
            self.assertTrue(all(pair['both_correct'] for pair in audit['paired_comparisons']))
            self.assertEqual(tree_hashes(SOURCE / 'seed'), original)

            def reject_edit(path, transform):
                original_bytes = path.read_bytes()
                path.write_text(transform(original_bytes.decode()))
                try:
                    with self.assertRaises((AssertionError, ValueError)):
                        analyze(root)
                finally:
                    path.write_bytes(original_bytes)

            trial = root / 'calibration_changed__notice_content__r1'

            def alter_content(text):
                check = json.loads(text)
                check['changed_content']['calibration.json'] += ' '
                return json.dumps(check)

            reject_edit(trial / 'check.json', alter_content)

            def remove_cached_usage(text):
                lines = [json.loads(line) for line in text.splitlines()]
                del lines[0]['response']['usage']['prompt_tokens_details']
                return '\n'.join(json.dumps(line) for line in lines) + '\n'

            reject_edit(trial / 'responses.jsonl', remove_cached_usage)

            def alter_ledger(text):
                usage = json.loads(text)
                usage['total_tokens'] += 1
                return json.dumps(usage)

            reject_edit(root / 'usage.json', alter_ledger)
            self.assertEqual(analyze(root)['status'], 'audit_passed')


if __name__ == '__main__':
    unittest.main()
