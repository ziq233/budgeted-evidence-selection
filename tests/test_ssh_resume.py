"""Offline tests: real local subprocess fixtures; no SSH or model requests."""
import base64
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from agentip.ssh_transport import SshTransport
from agentip.ssh_runtime import COMMON_REMOTE_NOTICE
from scripts import ssh_worker as worker
from scripts import compare_ssh_resume as study


class FakeClient:
    def __init__(self, config, api_path, budget):
        self.config, self.path, self.budget = config, api_path, budget

    def complete(self, messages, tools):
        if self.budget['used'] >= self.budget['limit']:
            raise RuntimeError('Budget reached before request')
        last = max(i for i, m in enumerate(messages) if m['role'] == 'user')
        remote = messages[last]['content'].startswith(COMMON_REMOTE_NOTICE)
        count = sum(m['role'] == 'tool' for m in messages[last + 1:])
        steps = [('run_command', {'argv': ['python', 'query_errors.py', '--db', worker.NEW]}),
                 ('read_file', {'path': 'incident_summary.json'}), ('read_file', {'path': 'requests.jsonl'})] if remote else [
                 ('read_file', {'path': 'build_index.py'}), ('read_file', {'path': 'query_errors.py'}),
                 ('run_command', {'argv': ['python', 'build_index.py']})]
        if count < len(steps):
            name, args = steps[count]
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call-' + str(len(messages)), 'type': 'function',
                 'function': {'name': name, 'arguments': json.dumps(args)}}]}
            reason = 'tool_calls'
        else:
            message, reason = {'role': 'assistant', 'content': 'Offline fixture completed'}, 'stop'
        body = {'model': self.config.model, 'choices': [{'message': message, 'finish_reason': reason}],
                'usage': {'prompt_tokens': 90, 'completion_tokens': 10, 'total_tokens': 100}}
        request = {'model': self.config.model, 'messages': deepcopy(messages), 'tools': tools,
                   'temperature': 0, 'enable_thinking': True, 'max_tokens': 8192}
        with self.path.open('a') as handle:
            handle.write(json.dumps({'request': request, 'response': body, 'seconds': 0.001}) + '\n')
        self.budget['used'] += 100
        return body


class FakeTransport:
    def __init__(self, host, key, log_path):
        self.log_path = log_path

    def call(self, operation, **values):
        payload = {'op': operation, **values}
        result = worker.dispatch(payload)
        if operation == 'identity':
            result['system'] = 'Linux'  # Simulated host identity; NOT cross-machine evidence.
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a') as handle:
            handle.write(json.dumps({'request': payload, 'response': {'ok': True, 'result': result}, 'seconds': 0.001}) + '\n')
        return result


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='agentip-ssh-test-')
        self.root = Path(self.temp.name)
        self.target = self.root / 'study/trial'
        (self.target / 'workspace').mkdir(parents=True)
        (self.target / 'venv/bin').mkdir(parents=True)
        (self.target / 'venv/bin/python').symlink_to(sys.executable)
        self.base = patch.object(worker, 'BASE', self.root)
        self.base.start()

    def tearDown(self):
        self.base.stop()
        self.temp.cleanup()

    def tool(self, name, args, timeout=5):
        return worker.dispatch({'op': 'tool', 'study': 'study', 'trial': 'trial', 'timeout_seconds': timeout,
                                'call': {'function': {'name': name, 'arguments': json.dumps(args)}}})

    def test_rejects_root_and_escaped_paths(self):
        with patch.object(worker.os, 'geteuid', return_value=0):
            with self.assertRaises(PermissionError):
                worker.dispatch({'op': 'identity'})
        for path in ('../outside', '/etc/passwd'):
            result = self.tool('read_file', {'path': path})
            self.assertFalse(result['ok'])
        with self.assertRaises(ValueError):
            worker.location({'study': '../bad', 'trial': 'trial'})

    def test_real_file_tools_and_python_mapping(self):
        self.assertTrue(self.tool('write_file', {'path': 'note.txt', 'content': '实际文本'})['ok'])
        self.assertEqual(self.tool('read_file', {'path': 'note.txt'})['content'], '实际文本')
        result = self.tool('run_command', {'argv': ['python', '-c', 'print(2+3)']})
        self.assertTrue(result['ok'])
        self.assertEqual(result['stdout'].strip(), '5')
        self.assertEqual(result['executed_argv'][0], str(self.target.resolve() / 'venv/bin/python'))

    def test_errors_preserved_without_package_mutation(self):
        result = self.tool('run_command', {'argv': ['python', '-c', 'import sys; sys.exit(7)']})
        self.assertFalse(result['ok'])
        self.assertEqual(result['exit_code'], 7)
        result = self.tool('run_command', {'argv': ['python', '-m', 'pip', 'install', 'fake-package']})
        self.assertFalse(result['ok'])
        self.assertEqual(result['error_type'], 'ValueError')
        result = self.tool('run_command', {'argv': ['python', '-c', 'import time; time.sleep(3)']}, timeout=1)
        self.assertFalse(result['ok'])
        self.assertEqual(result['error_type'], 'TimeoutExpired')

    def test_detector_hashes_opaque_bytes_without_sql(self):
        workspace = self.target / 'workspace'
        index = workspace / worker.NEW
        index.parent.mkdir(parents=True)
        index.write_bytes(b'not a SQLite database')
        script = workspace / 'query_errors.py'
        script.write_text("parser.add_argument('--db')\n")
        request = {'op': 'notice', 'study': 'study', 'trial': 'trial',
                   'index_sha256': worker.digest(index), 'query_sha256': worker.digest(script)}
        notice = worker.dispatch(request)
        self.assertEqual(notice['database_rows_read'], 0)
        self.assertEqual(notice['current_index'], worker.NEW)
        (workspace / 'duplicate.sqlite3').write_bytes(index.read_bytes())
        with self.assertRaises(ValueError):
            worker.dispatch(request)

    def test_ssh_failure_is_one_attempt_and_logged(self):
        key = self.root / 'test-identity'
        key.write_text('offline placeholder')
        log = self.root / 'ssh.jsonl'
        result = subprocess.CompletedProcess([], 255, '', 'Connection refused')
        with patch('agentip.ssh_transport.subprocess.run', return_value=result) as run:
            transport = SshTransport('offline.invalid', key, log)
            with self.assertRaisesRegex(RuntimeError, 'Connection refused'):
                transport.call('identity')
        self.assertEqual(run.call_count, 1)
        self.assertIn('agentip@offline.invalid', transport.argv)
        self.assertIn('BatchMode=yes', transport.argv)
        self.assertIn('StrictHostKeyChecking=yes', transport.argv)
        self.assertEqual(len(log.read_text().splitlines()), 1)


class PipelineTests(unittest.TestCase):
    def run_fake(self, root, limit=120000):
        config = Config('offline-not-a-key', 'https://offline.invalid/v1', study.MODEL, True, 10, 14, 10, [])
        with patch.object(study, 'load_config', return_value=config), patch.object(study, 'PolicyClient', FakeClient), \
             patch.object(study, 'SshTransport', FakeTransport), patch.object(worker, 'BASE', root / 'remote'):
            study.run(root / 'out', 'offline.invalid', root / 'not-used', limit)

    def test_complete_four_run_pipeline_and_notice_once(self):
        with tempfile.TemporaryDirectory(prefix='agentip-ssh-pipeline-') as temp:
            root = Path(temp)
            self.run_fake(root)
            summary = study.read(root / 'out/summary.json')
            self.assertEqual(summary['overall']['successful'], 4)
            self.assertEqual(summary['known_returned_tokens'], 1900)
            self.assertEqual(summary['execution_status'], 'finished')
            self.assertTrue(summary['normalized_first_requests_equal'])
            self.assertFalse((root / 'out/trial-01/notice.json').exists())
            self.assertEqual(study.read(root / 'out/trial-02/notice.json')['database_rows_read'], 0)
            self.assertEqual([r['mode'] for r in study.plan()], ['baseline', 'notice', 'notice', 'baseline'])

    def test_budget_failure_keeps_failed_and_unstarted_trials(self):
        with tempfile.TemporaryDirectory(prefix='agentip-ssh-budget-') as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, 'Budget reached'):
                self.run_fake(root, 400)
            manifest = study.read(root / 'out/manifest.json')
            self.assertEqual(manifest['execution_status'], 'interrupted')
            self.assertEqual([r['execution_status'] for r in manifest['trials']], ['failed', 'prepared', 'prepared', 'prepared'])
            self.assertEqual(study.read(root / 'out/interrupted.json')['known_returned_tokens'], 400)
            self.assertTrue((root / 'out/trial-01/events.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
