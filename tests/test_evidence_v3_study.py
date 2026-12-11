"""Exercise the complete pilot offline, including interruption accounting."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from scripts.compare_evidence_v3 import MODEL, collect, read, run_study

CONFIG = Config('offline-test', 'https://offline.invalid/v1', 'unused', False, 5, 14, 20, [])


class Transport:
    def __init__(self, number, fail):
        self.number, self.fail, self.calls = number, fail, 0

    def open(self, request, timeout):
        payload = json.loads(request.data)
        assert payload['model'] == MODEL and payload['enable_thinking'] is True
        assert payload['temperature'] == 0 and payload['max_tokens'] == 8192
        if self.fail:
            raise OSError('Expected offline connection failure')
        if self.number == 0:
            name, args = [('read_file', {'path': 'build_index.py'}),
                          ('read_file', {'path': 'query_errors.py'}),
                          ('run_command', {'argv': ['python', 'build_index.py']})][self.calls]
        elif self.calls == 0:
            name, args = 'run_command', {'argv': ['python', 'query_errors.py', '--db', 'volumes/session/events.sqlite3']}
        else:
            name, args = None, None
        self.calls += 1
        message = {'role': 'assistant', 'content': None if name else '完成'}
        if name:
            message['tool_calls'] = [{'id': 'offline-call', 'type': 'function',
                                     'function': {'name': name, 'arguments': json.dumps(args)}}]
        return io.BytesIO(json.dumps({'model': MODEL, 'choices': [{'message': message,
            'finish_reason': 'tool_calls' if name else 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}).encode())


class StudyTests(unittest.TestCase):
    def run_offline(self, fail_number=None, limit=1000):
        directory = tempfile.TemporaryDirectory(prefix='agentip-v3-study-')
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name) / 'study'
        clients = []

        def opener(*args):
            client = Transport(len(clients), len(clients) == fail_number)
            clients.append(client)
            return client

        with patch('scripts.compare_evidence_v3.load_config', return_value=CONFIG), \
             patch('scripts.compare_brief_notice.build_opener', side_effect=opener), redirect_stdout(io.StringIO()):
            if fail_number is not None:
                with self.assertRaisesRegex(OSError, 'Expected offline'):
                    run_study(folder, token_limit=limit)
            elif limit < 285:
                with self.assertRaisesRegex(RuntimeError, 'budget reached'):
                    run_study(folder, token_limit=limit)
            else:
                run_study(folder, token_limit=limit)
        return folder, clients

    def test_all_arms_and_tamper_detection(self):
        folder, clients = self.run_offline()
        summary = read(folder / 'summary.json')
        self.assertEqual(summary['known_returned_tokens'], 285)
        self.assertEqual(summary['audit_errors'], [])
        self.assertEqual(len(clients), 9)
        self.assertTrue(all(g['successful'] == 2 and g['total_tokens'] == 60 for g in summary['groups'].values()))
        rows = read(folder / 'results.json')
        self.assertTrue(all(r['successful'] for r in rows))
        self.assertEqual(sum(r['task_verified_by_runtime'] for r in rows), 2)
        api_path = folder / rows[0]['name'] / 'resume_api.jsonl'
        events = [json.loads(line) for line in api_path.read_text().splitlines()]
        events[0]['request']['temperature'] = 1
        api_path.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
        with self.assertRaisesRegex(ValueError, 'Pilot audit failed'):
            collect(folder)

    def test_api_failure_retains_unknown_usage_and_no_retry(self):
        folder, clients = self.run_offline(fail_number=1)
        summary = read(folder / 'summary.json')
        self.assertEqual(len(clients), 2)
        self.assertEqual(summary['known_returned_tokens'], 45)
        self.assertEqual(summary['unknown_usage_requests'], 1)
        rows = read(folder / 'results.json')
        self.assertEqual(rows[0]['execution_status'], 'failed')
        self.assertTrue(all(r['execution_status'] == 'prepared' and r['usage']['api_attempts'] == 0 for r in rows[1:]))
        self.assertIsNone(summary['groups']['baseline']['total_tokens'])

    def test_budget_stop_and_seed_failure(self):
        folder, clients = self.run_offline(limit=45)
        self.assertEqual(read(folder / 'summary.json')['known_returned_tokens'], 45)
        self.assertTrue((folder / 'interrupted.json').exists())
        folder, clients = self.run_offline(fail_number=0)
        summary = read(folder / 'summary.json')
        self.assertEqual(len(clients), 1)
        self.assertEqual(summary['unknown_usage_requests'], 1)
        self.assertTrue(all(g['finished'] == 0 for g in summary['groups'].values()))


if __name__ == '__main__':
    unittest.main()
