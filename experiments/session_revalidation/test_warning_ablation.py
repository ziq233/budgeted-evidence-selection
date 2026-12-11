import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation.live_pilot import hash_bytes
from experiments.session_revalidation.warning_ablation import (
    GENERIC, analyze, load, resume_messages, run, tree_hashes, validate_seed,
)


SOURCE = Path(__file__).resolve().parents[2] / 'runs/session-revalidation-live-20261010'


class SuccessfulFakeAPI:
    """A deterministic test agent that recomputes outputs; no network access."""
    def open(self, request, timeout):
        payload = json.loads(request.data)
        messages = payload['messages']
        last_user = max(i for i, m in enumerate(messages) if m['role'] == 'user')
        count = sum(m['role'] == 'tool' for m in messages[last_user + 1:])
        scripts = ['01_calibrate.py', '02_group.py', '03_effect.py', '04_draft.py', '05_publish.py']
        message = {'role': 'assistant', 'content': 'Completed.' if count == len(scripts) else ''}
        if count < len(scripts):
            message['tool_calls'] = [{'id': f'fake_call_{count}', 'type': 'function',
                                     'function': {'name': 'run_python',
                                                  'arguments': json.dumps({'path': scripts[count]})}}]
        return io.BytesIO(json.dumps({'choices': [{'message': message,
                                                  'finish_reason': 'tool_calls' if count < 5 else 'stop'}],
                                      'usage': {'prompt_tokens': 10, 'completion_tokens': 5,
                                                'total_tokens': 15}}).encode())


class WarningAblationTests(unittest.TestCase):
    def test_generic_and_neutral_do_not_probe_environment_or_change_prefix(self):
        prefix = [{'role': 'user', 'content': 'original question'},
                  {'role': 'assistant', 'content': 'original answer'}]
        unchanged = json.loads(json.dumps(prefix))
        with patch('experiments.session_revalidation.warning_ablation.revalidate',
                   side_effect=AssertionError('unexpected detector access')):
            generic, check = resume_messages(prefix, Path('/absent'), Path('/absent'), 'generic')
            neutral, _ = resume_messages(prefix, Path('/absent'), Path('/absent'), 'none')
        self.assertIsNone(check)
        self.assertEqual(generic[:-1], unchanged)
        self.assertEqual(prefix, unchanged)
        self.assertEqual(generic[-1]['content'], neutral[-1]['content'] + '\n' + GENERIC)
        self.assertNotIn('calibration', generic[-1]['content'])

    def test_source_corruption_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source'
            source.mkdir()
            shutil.copytree(SOURCE / 'seed', source / 'seed')
            shutil.copy(SOURCE / 'seed_summary.json', source)
            (source / 'seed/workspace/calibration.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'workspace hash mismatch'):
                validate_seed(source)

    def test_real_workspace_paired_run_audit_and_tamper_detection_without_api(self):
        before = tree_hashes(SOURCE / 'seed')
        config = Config('test-key', 'https://test.invalid/v1', 'qwen3.8-max', False,
                        60, 24, 15, [])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with patch('experiments.session_revalidation.live_pilot.load_config', return_value=config), \
                 patch('experiments.session_revalidation.live_pilot.build_opener',
                       return_value=SuccessfulFakeAPI()), contextlib.redirect_stdout(io.StringIO()):
                run(SOURCE, output, 400_000)
            audit = analyze(output)
            self.assertEqual(audit['trials'], 12)
            self.assertEqual(audit['requests'], 72)
            self.assertEqual(audit['resume_tokens'], 1080)
            self.assertTrue(all(g['correct'] == 2 for g in audit['groups']))
            changed = load(output / 'calibration_changed__closure__r1/check.json')
            self.assertEqual(changed['changed_paths'], ['calibration.json'])
            self.assertEqual(tree_hashes(SOURCE / 'seed'), before)
            target = output / 'unchanged__none__r1/responses.jsonl'
            response_log = [json.loads(x) for x in target.read_text().splitlines()]
            response_log[0]['response']['usage']['total_tokens'] += 1
            target.write_text('\n'.join(json.dumps(x) for x in response_log) + '\n')
            with self.assertRaises(AssertionError):
                analyze(output)


if __name__ == '__main__':
    unittest.main()
