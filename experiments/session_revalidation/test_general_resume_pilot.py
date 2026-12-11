"""No-network tests of preparation isolation, provider accounting and failure."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation import general_resume_pilot as pilot
from experiments.session_revalidation.warning_ablation import load


class FakeProvider:
    def __init__(self, root, bad_usage=False):
        self.root, self.bad_usage, self.calls = root, bad_usage, 0

    def open(self, request, timeout):
        self.calls += 1
        protocol = load(self.root / 'protocol.json')
        assert len(protocol['order']) == 18
        assert load(self.root / 'prepared.json')['model_calls'] == 0
        for entry in protocol['order']:
            for file in ('bundle.json', 'initial_messages.json', 'initial_workspace_sha256.json'):
                assert (self.root / pilot.trial_name(*entry) / file).is_file()
        payload = json.loads(request.data)
        messages = payload['messages']
        last_user = max(i for i, m in enumerate(messages) if m['role'] == 'user')
        completed = sum(m['role'] == 'tool' for m in messages[last_user + 1:])
        plan = [('run_python', 'prepare.py'), ('read_file', 'prepared.json'),
                ('run_python', 'publish.py'), ('read_file', 'result.json'),
                ('read_file', 'report.txt')]
        if completed < len(plan):
            name, path = plan[completed]
            message = {'role': 'assistant', 'content': '', 'tool_calls': [{
                'id': f'fake_{self.calls}', 'type': 'function', 'function': {
                    'name': name, 'arguments': json.dumps({'path': path})}}]}
            finish = 'tool_calls'
        else:
            message = {'role': 'assistant', 'content': '已完成计算并核对最终结果与报告。'}
            finish = 'stop'
        usage = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
        if not self.bad_usage:
            usage['prompt_tokens_details'] = {'cached_tokens': 3}
        return io.BytesIO(json.dumps({'choices': [{'message': message, 'finish_reason': finish}],
                                      'usage': usage}).encode())


@contextlib.contextmanager
def offline(fake):
    reference = load(pilot.REFERENCE)
    config = Config('offline-credential-not-sent', reference['base_url'], reference['model'],
                    False, 60, 24, 15, [])
    with patch('experiments.session_revalidation.live_pilot.load_config', return_value=config), \
         patch('experiments.session_revalidation.live_pilot.build_opener', return_value=fake), \
         contextlib.redirect_stdout(io.StringIO()):
        yield


class GeneralResumePilotTests(unittest.TestCase):
    def test_all_inputs_frozen_full_history_and_same_evidence_before_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            fake = FakeProvider(root)
            with offline(fake):
                pilot.prepare(root)
            self.assertEqual(fake.calls, 0)
            protocol = load(root / 'protocol.json')
            self.assertEqual(set(map(tuple, protocol['order'])), {
                (s, p, r) for s in pilot.SCENARIOS for p in pilot.POLICIES for r in (1, 2)})
            for scenario in pilot.SCENARIOS:
                prefix = load(root / 'seeds' / scenario / 'messages.json')
                hashes, views = [], {p: [] for p in pilot.POLICIES}
                for policy in pilot.POLICIES:
                    for rep in (1, 2):
                        trial = root / pilot.trial_name(scenario, policy, rep)
                        initial, bundle = load(trial / 'initial_messages.json'), load(trial / 'bundle.json')
                        self.assertEqual(initial[:-1], prefix)
                        self.assertTrue(initial[-1]['content'].startswith(pilot.RESUME + '\n' + pilot.SHARED + '\n'))
                        hashes.append(load(trial / 'initial_workspace_sha256.json'))
                        for p in pilot.POLICIES:
                            views[p].append(pilot.guard.render(bundle, p))
                self.assertTrue(all(h == hashes[0] for h in hashes))
                for rendered in views.values():
                    self.assertTrue(all(v == rendered[0] for v in rendered))

    def test_real_fixture_continuations_and_strict_raw_usage_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            fake = FakeProvider(root)
            with offline(fake):
                pilot.run(root)
            audit = pilot.analyze(root)
            self.assertEqual(audit['correct'], 18)
            self.assertEqual(audit['requests'], fake.calls)
            self.assertEqual(fake.calls, 108)
            self.assertEqual(audit['total_tokens'], 1620)
            self.assertEqual(audit['cached_prompt_tokens_included_in_total'], 324)
            usage = load(root / 'usage.json')
            usage['total_tokens'] += 1
            (root / 'usage.json').write_text(json.dumps(usage))
            with self.assertRaises(AssertionError):
                pilot.analyze(root)

    def test_bad_cache_accounting_is_preserved_and_never_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            fake = FakeProvider(root, bad_usage=True)
            with offline(fake):
                with self.assertRaises(ValueError):
                    pilot.run(root)
                self.assertEqual(fake.calls, 1)
                failure = load(root / 'failure.json')
                self.assertEqual(failure['attempted_requests'], 1)
                self.assertEqual(failure['completed_trials'], 0)
                trial = root / pilot.trial_name(*load(root / 'protocol.json')['order'][0])
                self.assertEqual(load(trial / 'state.json')['status'], 'failed')
                self.assertEqual(len((trial / 'responses.jsonl').read_text().splitlines()), 1)
                with self.assertRaises(FileExistsError):
                    pilot.run(root)
                self.assertEqual(fake.calls, 1)


if __name__ == '__main__':
    unittest.main()
