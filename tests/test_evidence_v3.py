"""Offline checks using real task tools and fake model responses; no API access."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from agentip.runtime import Experiment, fork_run
from agentip.evidence_runtime import EvidenceExperiment
from agentip.eee.v3.checkpoint import build_checkpoint
from agentip.eee.v3.dependencies import analyze_script
from agentip.eee.v3.evidence import EvidenceSession
from agentip.eee.v3.protocol import publication_key
from agentip.tools import ToolExecutor
from scripts.compare_log_resume import EXAMPLES, INPUTS, OLD_INDEX, NEW_INDEX, validate
from scripts.compare_notice_policy import jsonl

CONFIG = Config('offline-test', 'https://offline.invalid/v1', 'offline-model', True, 5, 14, 20, [])


def call(name, **arguments):
    return {'id': 'reused-across-turns', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}


class FakeClient:
    def __init__(self, actions):
        self.actions, self.requests = iter(actions), []

    def complete(self, messages, tools):
        self.requests.append(deepcopy(messages))
        action = next(self.actions)
        message = {'role': 'assistant', 'content': None if action else '完成。'}
        if action:
            message['tool_calls'] = [action]
        return {'choices': [{'message': message, 'finish_reason': 'tool_calls' if action else 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='agentip-v3-')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.python = Path(sys.executable).absolute()
        self.seed_client = FakeClient([
            call('read_file', path='build_index.py'), call('read_file', path='query_errors.py'),
            call('run_command', argv=['python', 'build_index.py'])])
        Experiment(CONFIG, self.root, self.seed_client).start('seed', self.python, 'offline fixture',
            [EXAMPLES / name for name in INPUTS], pause_after_file=OLD_INDEX)
        self.seed = self.root / 'seed'
        self.state = json.loads((self.seed / 'checkpoint.json').read_text())
        self.capture = build_checkpoint(self.state, self.seed / 'workspace')
        fork_run(self.root, 'seed', 'trial')
        self.workspace = self.root / 'trial/workspace'
        (self.workspace / NEW_INDEX).parent.mkdir(parents=True)
        shutil.move(self.workspace / OLD_INDEX, self.workspace / NEW_INDEX)

    def session(self, verifier=None):
        return EvidenceSession(self.capture, self.workspace, self.python, ['.'], verifier)

    def query(self, session):
        invocation = call('run_command', argv=['python', 'query_errors.py', '--db', NEW_INDEX])
        session.before_tool(invocation)
        result = ToolExecutor(self.python, self.workspace, 20).execute(invocation)
        self.assertTrue(result['ok'])
        session.record_result(invocation, result)
        return session.refresh('after_tool')

    def test_static_sqlite_edges_and_override(self):
        source = (EXAMPLES / 'query_errors.py').read_text()
        step = analyze_script(source, 'query_errors.py', ['--db', NEW_INDEX])
        self.assertEqual(step['inputs'], [NEW_INDEX])
        self.assertEqual(step['outputs'], ['incident_summary.json'])
        self.assertEqual(step['unknown'], [])
        db = next(item for item in step['accesses'] if item['kind'] == 'sqlite')
        self.assertTrue(db['read'])
        self.assertFalse(db['write'])
        self.assertEqual(db['parameter'], '--db')
        dynamic = analyze_script('import os\nopen(os.getenv("INPUT")).read()', 'dynamic.py')
        self.assertTrue(dynamic['unknown'])

    def test_capture_and_read_only_identity_notice(self):
        self.assertEqual(self.capture['next_script'], 'query_errors.py')
        self.assertEqual(self.capture['completed_observations'], ['build_index.py'])
        session = self.session('log-summary-v1')
        with patch('agentip.eee.v3.evidence.verify_log_summary', side_effect=AssertionError('too early')):
            first = session.prepare()
            second = session.refresh('unchanged')
        self.assertEqual(first['next_argv'], ['python', 'query_errors.py', '--db', NEW_INDEX])
        self.assertEqual(first['blocked'], [])
        self.assertEqual(publication_key(first), publication_key(second))
        self.assertEqual(first['detector_database_rows_read'], 0)
        self.assertIsNone(first['verification'])

    def test_ambiguity_and_sidecars_are_visible(self):
        shutil.copy2(self.workspace / NEW_INDEX, self.workspace / 'another.sqlite3')
        with self.assertRaisesRegex(ValueError, 'found 2'):
            self.session().prepare()
        (self.workspace / NEW_INDEX).with_name('events.sqlite3-wal').write_bytes(b'changed')
        receipt = EvidenceSession(self.capture, self.workspace, self.python, ['volumes']).prepare()
        self.assertTrue(any('sqlite_sidecar' in reason for reason in receipt['blocked']))
        self.assertIsNone(receipt['next_argv'])

    def test_verification_invalidation_and_wrong_artifact(self):
        session = self.session('log-summary-v1')
        session.prepare()
        receipt = self.query(session)
        self.assertTrue(receipt['verification']['passed'])
        output = self.workspace / 'incident_summary.json'
        wrong = json.loads(output.read_text())
        wrong['total_errors'] = 999
        output.write_text(json.dumps(wrong))
        changed = session.refresh('external_change')
        self.assertFalse(changed['verification']['passed'])
        self.assertTrue(changed['changed_since_previous'])
        self.assertEqual(json.loads(output.read_text())['total_errors'], 999)
        (self.workspace / 'requests.jsonl').write_text((self.workspace / 'requests.jsonl').read_text() + '\n')
        changed = session.refresh('external_input_change')
        self.assertIn('protected_file_changed:requests.jsonl', changed['blocked'])

    def test_help_is_not_success_and_mutations_invalidate(self):
        session = self.session('log-summary-v1')
        session.prepare()
        invocation = call('run_command', argv=['python', 'query_errors.py', '--help'])
        session.before_tool(invocation)
        with self.assertRaisesRegex(RuntimeError, 'No current'):
            session.compact_result()
        result = ToolExecutor(self.python, self.workspace, 20).execute(invocation)
        session.record_result(invocation, result)
        receipt = session.refresh('after_help')
        self.assertFalse(receipt['next_step_executed'])
        self.assertIsNone(receipt['verification'])

    def test_runtime_keeps_errors_delivers_once_and_verifies(self):
        client = FakeClient([
            call('run_command', argv=['ls', 'does-not-exist']),
            call('run_command', argv=['python', 'query_errors.py', '--db', NEW_INDEX]),
            call('read_file', path='incident_summary.json'), None])
        result = EvidenceExperiment(CONFIG, self.root, client).resume_with_evidence(
            'trial', self.python, self.capture, ['.'], 'log-summary-v1')
        self.assertTrue(result['task_verified'])
        self.assertEqual(result['segment']['failed_tool_calls'], 1)
        notice = json.loads((self.root / 'trial/notice_v3.json').read_text())['text']
        for messages in client.requests:
            self.assertEqual(sum(str(m.get('content', '')).count(notice) for m in messages), 1)
        events = jsonl(self.root / 'trial/events.jsonl')
        failures = [e for e in events if e['kind'] == 'tool_result' and not e['result']['ok']]
        self.assertEqual(len(failures), 1)
        self.assertNotEqual(failures[0]['result']['exit_code'], 0)
        self.assertIn('does-not-exist', failures[0]['result']['stderr'])
        # Failed ls changed no evidence; successful query delivered one fresh receipt.
        self.assertEqual(sum(e['kind'] == 'tool_evidence_delivered' for e in events), 1)
        checks, errors = validate(self.workspace, self.seed / 'workspace', NEW_INDEX)
        self.assertTrue(all(checks.values()))
        self.assertEqual(errors, [])

    def test_final_without_output_is_failure_without_retry(self):
        client = FakeClient([None])
        with self.assertRaisesRegex(RuntimeError, 'without passing'):
            EvidenceExperiment(CONFIG, self.root, client).resume_with_evidence(
                'trial', self.python, self.capture, ['.'], 'log-summary-v1')
        self.assertEqual(len(client.requests), 1)
        state = json.loads((self.root / 'trial/checkpoint.json').read_text())
        self.assertEqual(state['status'], 'failed')
        self.assertFalse(state['task_verified'])

    def test_seed_and_mismatched_history_refused(self):
        experiment = EvidenceExperiment(CONFIG, self.root, FakeClient([]))
        with self.assertRaisesRegex(ValueError, 'Fork'):
            experiment.resume_with_evidence('seed', self.python, self.capture)
        altered = deepcopy(self.capture)
        altered['history_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'exact message history'):
            experiment.resume_with_evidence('trial', self.python, altered)


if __name__ == '__main__':
    unittest.main()
