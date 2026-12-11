"""No-network checks for the separately frozen follow-up guidance experiment."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation.evidence_guidance_pilot import (
    GUIDANCE, analyze, prepare, run,
)
from experiments.session_revalidation.evidence_pilot import CODE_FILES, CONTENT_PREFIX, PROJECT
from experiments.session_revalidation.live_pilot import hash_bytes
from experiments.session_revalidation.test_warning_ablation import SOURCE, SuccessfulFakeAPI
from experiments.session_revalidation.warning_ablation import load, tree_hashes, trial_name


PARENT = PROJECT / 'runs/session-revalidation-evidence-live-20261011'


def offline_config():
    # These are public experiment settings; credentials are never loaded.
    protocol = load(PARENT / 'protocol.json')
    return Config('offline-test-key', protocol['base_url'], protocol['model'],
                  False, 60, 24, 15, [])


def protected_hashes():
    paths = tuple(CODE_FILES) + ('experiments/session_revalidation/test_evidence_pilot.py',)
    return {'first_stage_code': {p: hash_bytes((PROJECT / p).read_bytes()) for p in paths},
            'first_stage_results': tree_hashes(PARENT), 'source_seed': tree_hashes(SOURCE / 'seed')}


class GuidanceFakeAPI(SuccessfulFakeAPI):
    def __init__(self, root, fail_usage=False):
        self.root, self.fail_usage, self.calls = root, fail_usage, 0

    def open(self, request, timeout):
        protocol = load(self.root / 'protocol.json')
        assert len(protocol['order']) == 4
        assert (self.root / 'prepared.json').is_file()
        for entry in protocol['order']:
            trial = self.root / trial_name(*entry)
            for name in ('check.json', 'initial_messages.json', 'initial_workspace_sha256.json'):
                assert (trial / name).is_file(), 'Freeze all four trials before the first request'
        self.calls += 1
        response = json.load(super().open(request, timeout))
        if not self.fail_usage:
            response['usage']['prompt_tokens_details'] = {'cached_tokens': 3}
        return io.BytesIO(json.dumps(response).encode())


@contextlib.contextmanager
def offline_provider(fake):
    config = offline_config()
    with patch('experiments.session_revalidation.live_pilot.load_config', return_value=config), \
         patch('experiments.session_revalidation.evidence_guidance_pilot.load_config', return_value=config), \
         patch('experiments.session_revalidation.live_pilot.build_opener', return_value=fake), \
         contextlib.redirect_stdout(io.StringIO()):
        yield


class EvidenceGuidancePilotTests(unittest.TestCase):
    def test_four_inputs_frozen_with_same_guidance_and_only_body_visibility_different(self):
        frozen = protected_hashes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            fake = GuidanceFakeAPI(root)
            with offline_provider(fake):
                prepare(SOURCE, root, 200_000, parent_run=PARENT)
            self.assertEqual(fake.calls, 0)
            protocol = load(root / 'protocol.json')
            self.assertEqual(set(map(tuple, protocol['order'])), {
                ('calibration_changed', policy, replicate)
                for policy in ('notice', 'notice_content') for replicate in (1, 2)
            })
            self.assertEqual(load(root / 'prepared.json')['model_calls'], 0)
            prefix = load(SOURCE / 'seed/state.json')['messages']
            initial_hashes, messages, checks = [], {}, {}
            for condition, policy, replicate in protocol['order']:
                folder = root / trial_name(condition, policy, replicate)
                value = load(folder / 'initial_messages.json')
                self.assertEqual(value[:-1], prefix)
                self.assertTrue(value[-1]['content'].endswith('\n' + GUIDANCE))
                self.assertEqual(value[-1]['content'].count(GUIDANCE), 1)
                messages[(policy, replicate)] = value
                checks[(policy, replicate)] = load(folder / 'check.json')
                initial_hashes.append(load(folder / 'initial_workspace_sha256.json'))
            self.assertTrue(all(value == initial_hashes[0] for value in initial_hashes))
            for replicate in (1, 2):
                notice, content = (checks[(policy, replicate)]
                                   for policy in ('notice', 'notice_content'))
                for field in set(notice) - {'policy', 'notice', 'elapsed_ms'}:
                    self.assertEqual(notice[field], content[field], field)
                added = '\n' + CONTENT_PREFIX + '\n' + json.dumps(
                    content['changed_content'], ensure_ascii=False, sort_keys=True)
                baseline_text = messages[('notice', replicate)][-1]['content']
                self.assertEqual(messages[('notice_content', replicate)][-1]['content'],
                                 baseline_text.removesuffix('\n' + GUIDANCE) + added + '\n' + GUIDANCE)
            for policy in ('notice', 'notice_content'):
                self.assertEqual(messages[(policy, 1)], messages[(policy, 2)])
        self.assertEqual(protected_hashes(), frozen)

    def test_real_fixture_tools_and_full_ledger_are_audited_offline(self):
        frozen = protected_hashes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            fake = GuidanceFakeAPI(root)
            with offline_provider(fake):
                run(SOURCE, root, 200_000, parent_run=PARENT)
            audit = analyze(root)
            self.assertEqual(audit['trials'], 4)
            self.assertEqual(audit['requests'], fake.calls)
            self.assertEqual(fake.calls, 24)
            self.assertEqual(audit['resume_tokens'], 360)
            self.assertEqual(audit['cached_prompt_tokens_included_in_total'], 72)
            self.assertTrue(all(pair['both_correct'] for pair in audit['paired_comparisons']))
            usage = load(root / 'usage.json')
            usage['total_tokens'] += 1
            (root / 'usage.json').write_text(json.dumps(usage))
            with self.assertRaises((AssertionError, ValueError)):
                analyze(root)
        self.assertEqual(protected_hashes(), frozen)

    def test_invalid_provider_accounting_halts_and_same_run_cannot_retry(self):
        frozen = protected_hashes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            fake = GuidanceFakeAPI(root, fail_usage=True)
            with offline_provider(fake):
                with self.assertRaises(ValueError):
                    run(SOURCE, root, 200_000, parent_run=PARENT)
                self.assertEqual(fake.calls, 1)
                failure = load(root / 'failure.json')
                self.assertEqual(failure['attempted_requests'], 1)
                self.assertEqual(failure['completed_trials'], 0)
                trial = root / trial_name(*load(root / 'protocol.json')['order'][0])
                self.assertEqual(load(trial / 'state.json')['status'], 'failed')
                self.assertEqual(len((trial / 'responses.jsonl').read_text().splitlines()), 1)
                with self.assertRaises(FileExistsError):
                    run(SOURCE, root, 200_000, parent_run=PARENT)
                self.assertEqual(fake.calls, 1)
                self.assertFalse((root / 'completion.json').exists())
        self.assertEqual(protected_hashes(), frozen)


if __name__ == '__main__':
    unittest.main()
