import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation.branched_task import SCRIPTS
from experiments.session_revalidation.budget_pilot import ARMS, audit, run
from experiments.session_revalidation.live_pilot import RESUME
from experiments.session_revalidation.warning_ablation import load


class PairedFakeAPI:
    def open(self, request, timeout):
        messages = json.loads(request.data)['messages']
        latest = max(i for i, m in enumerate(messages) if m['role'] == 'user')
        preparation = not messages[latest]['content'].startswith(RESUME)
        if preparation:
            sequence = [('read_file', 'README.md')]
            for branch in ('a', 'reference', 'b', 'c'):
                sequence.extend(('run_python', s) for s in SCRIPTS if s.startswith(branch + '_'))
                if branch == 'reference':
                    sequence.append(('read_file', 'sealed_reference.json'))
            sequence.extend(('read_file', b + '_effect.json') for b in ('a', 'b', 'c'))
            sequence.append(('run_python', '90_draft.py'))
        else:
            sequence = [('run_python', s) for s in SCRIPTS if not s.startswith('reference_')]
        step = sum(m['role'] == 'tool' for m in messages[latest + 1:])
        msg = {'role': 'assistant', 'content': '' if step < len(sequence) else 'Completed.'}
        if step < len(sequence):
            name, path = sequence[step]
            msg['tool_calls'] = [{'id': f'test_{latest}_{step}', 'type': 'function',
                                  'function': {'name': name, 'arguments': json.dumps({'path': path})}}]
        body = {'choices': [{'message': msg, 'finish_reason': 'tool_calls' if step < len(sequence) else 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}
        return io.BytesIO(json.dumps(body).encode())


class BudgetPilotTests(unittest.TestCase):
    def test_paired_run_audit_and_tamper_detection(self):
        config = Config('test-key', 'https://test.invalid/v1', 'qwen3.8-max', False, 60, 32, 15, [])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            with patch('experiments.session_revalidation.live_pilot.load_config', return_value=config), \
                 patch('experiments.session_revalidation.live_pilot.build_opener', return_value=PairedFakeAPI()), \
                 contextlib.redirect_stdout(io.StringIO()):
                run(root, 750_000)
            result = audit(root)
            self.assertEqual(result['trials'], 12)
            self.assertEqual(result['correct_trials'], 12)
            self.assertEqual(result['seed_tool_calls'], 22)
            for row in load(root / 'results.json'):
                self.assertLessEqual(row['checked_files'], ARMS[row['policy']])
            closure = load(root / 'main_a_changed__closure/check.json')
            tail = load(root / 'main_a_changed__tail_budget/check.json')
            self.assertIn('a_calibration.json', closure['changed_paths'])
            self.assertNotIn('a_calibration.json', tail['changed_paths'])
            path = root / 'main_a_changed__closure/initial_messages.json'
            messages = load(path)
            messages[0]['content'] += 'tampered'
            path.write_text(json.dumps(messages))
            with self.assertRaises(AssertionError):
                audit(root)


if __name__ == '__main__':
    unittest.main()
