"""Offline complete pilot and interruption audit; all usage below is fixture data."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from scripts.compare_continuation import MODEL, collect, run_study
from test_continuation import ResultConsumer, response, tool

CONFIG = Config('offline-test', 'https://offline.invalid/v1', 'fixture', False, 5, 12, 20, [])


class RecordedFixture:
    def __init__(self, config, path, budget):
        self.config, self.path, self.budget = config, path, budget
        if path.name.endswith('_seed_api.jsonl'):
            scripts = ['extract_a.py', 'extract_b.py', 'merge_errors.py'] if path.name.startswith('sharded') else ['build_index.py', 'query_errors.py']
            self.actions = iter([tool('read_file', path=name) for name in scripts]
                                + [tool('run_command', argv=['python', scripts[0]])])
            self.consumer = None
        else:
            self.consumer = ResultConsumer()

    def complete(self, messages, tools):
        if self.budget['used'] >= self.budget['limit']:
            raise RuntimeError('Fixture returned-token budget reached')
        body = self.consumer.complete(messages, tools) if self.consumer else response(next(self.actions))
        self.budget['used'] += body['usage']['total_tokens']
        request = {'model': self.config.model, 'enable_thinking': True, 'temperature': 0, 'max_tokens': 8192,
                   'messages': messages, 'tools': tools}
        with self.path.open('a') as handle:
            handle.write(json.dumps({'request': request, 'response': body}) + '\n')
        return body


class PilotTests(unittest.TestCase):
    def run_fixture(self, limit=120000):
        directory = tempfile.TemporaryDirectory(prefix='agentip-pilot-fixture-')
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name) / 'study'
        with patch('scripts.compare_continuation.load_config', return_value=CONFIG), redirect_stdout(io.StringIO()):
            if limit < 420:
                with self.assertRaisesRegex(RuntimeError, 'Fixture returned-token budget'):
                    run_study(folder, token_limit=limit, client_factory=RecordedFixture)
            else:
                run_study(folder, token_limit=limit, client_factory=RecordedFixture)
        return folder

    def test_entire_frozen_matrix_and_one_field_intervention(self):
        folder = self.run_fixture()
        summary = json.loads((folder / 'summary.json').read_text())
        self.assertEqual(summary['audit_errors'], [])
        self.assertTrue(summary['initial_requests_equal_except_evidence_id'])
        self.assertEqual(summary['known_returned_tokens'], 465)
        self.assertTrue(all(group['successful'] == 2 for group in summary['groups']))
        groups = {(g['task'], g['detail']): g for g in summary['groups']}
        self.assertEqual(groups['log', 'status']['model_calls'], 6)
        self.assertEqual(groups['log', 'full']['model_calls'], 4)
        self.assertEqual(groups['sharded', 'status']['model_calls'], 8)
        self.assertEqual(groups['sharded', 'full']['model_calls'], 6)
        self.assertEqual(groups['log', 'full']['result_reads'], 0)

    def test_budget_stops_without_replay_and_keeps_unstarted_trials(self):
        folder = self.run_fixture(limit=100)
        manifest = json.loads((folder / 'manifest.json').read_text())
        interrupted = json.loads((folder / 'interrupted.json').read_text())
        self.assertEqual(manifest['execution_status'], 'interrupted')
        self.assertEqual(interrupted['known_returned_tokens'], 105)
        self.assertEqual(sum(trial['status'] == 'failed' for trial in manifest['trials']), 1)
        self.assertEqual(sum(trial['status'] == 'unstarted' for trial in manifest['trials']), 7)
        self.assertFalse((folder / manifest['trials'][0]['name'] / 'resume_api.jsonl').exists())
        summary = collect(folder)
        self.assertIsNone(summary['initial_requests_equal_except_evidence_id'])
        self.assertEqual(summary['initial_requests_observed'], {'log': 0, 'sharded': 0})

    def test_changed_seed_input_stops_before_preparing_continuations(self):
        class MutatingSeedFixture(RecordedFixture):
            def complete(self, messages, tools):
                if not hasattr(self, 'mutated'):
                    path = self.path.parent / 'log-seed/workspace/requests.jsonl'
                    path.write_text(path.read_text() + '\n')
                    self.mutated = True
                return super().complete(messages, tools)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'study'
            with patch('scripts.compare_continuation.load_config', return_value=CONFIG), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'Seed input or script changed'):
                    run_study(folder, client_factory=MutatingSeedFixture)
            manifest = json.loads((folder / 'manifest.json').read_text())
            self.assertEqual(manifest['seeds']['log']['status'], 'failed')
            self.assertTrue(all(trial['status'] == 'unstarted' for trial in manifest['trials']))

    def test_independent_collection_rejects_modified_artifact(self):
        folder = self.run_fixture()
        artifact = folder / 'log-trial-1/workspace/incident_summary.json'
        actual = json.loads(artifact.read_text())
        actual['total_errors'] = 999
        artifact.write_text(json.dumps(actual))
        with self.assertRaisesRegex(ValueError, 'pilot audit failed'):
            collect(folder)
        self.assertEqual(json.loads(artifact.read_text())['total_errors'], 999)

    def test_metadata_queries_survive_capture_and_interpreter_audit(self):
        class InspectingConsumer:
            def __init__(self):
                self.first, self.delegate = True, ResultConsumer()

            def complete(self, messages, tools):
                if self.first:
                    self.first = False
                    return response(tool('run_command', argv=['ls', '-laR', '.']))
                return self.delegate.complete(messages, tools)

        class MetadataFixture(RecordedFixture):
            def __init__(self, config, path, budget):
                super().__init__(config, path, budget)
                if self.consumer:
                    self.consumer = InspectingConsumer()
                else:
                    actions = list(self.actions)
                    self.actions = iter(actions[:-1] + [tool('run_command', argv=['pwd']),
                        tool('run_command', argv=['which', 'python'])] + actions[-1:])

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'study'
            with patch('scripts.compare_continuation.load_config', return_value=CONFIG), redirect_stdout(io.StringIO()):
                summary = run_study(folder, client_factory=MetadataFixture)
            self.assertTrue(all(group['successful'] == 2 for group in summary['groups']))
            self.assertTrue(summary['initial_requests_equal_except_evidence_id'])
            capture = json.loads((folder / 'log_capture.json').read_text())
            self.assertEqual(len([item for item in capture['historical_observations']
                                  if item['kind'] in ('working_directory', 'command_lookup')]), 2)
            self.assertEqual(capture['unknown'], [])
            state = json.loads((folder / 'log-trial-2/checkpoint.json').read_text())
            self.assertEqual(state['segments'][-1]['evidence_deliveries'], 1)

    def test_unknown_capture_is_saved_with_command_and_failure_phase(self):
        class OpaqueFixture(RecordedFixture):
            def __init__(self, config, path, budget):
                super().__init__(config, path, budget)
                actions = list(self.actions)
                self.actions = iter(actions[:-1] + [tool('run_command', argv=['sh', '-c', 'true'])] + actions[-1:])

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'study'
            with patch('scripts.compare_continuation.load_config', return_value=CONFIG), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'unresolved effects'):
                    run_study(folder, client_factory=OpaqueFixture)
            capture = json.loads((folder / 'log_capture.json').read_text())
            error = json.loads((folder / 'interrupted.json').read_text())
            self.assertEqual(capture['unknown_details'][0]['requested_argv'], ['sh', '-c', 'true'])
            self.assertEqual(error['phase'], {'kind': 'task_capture', 'task': 'log'})
            manifest = json.loads((folder / 'manifest.json').read_text())
            self.assertTrue(all(trial['status'] == 'unstarted' for trial in manifest['trials']))


if __name__ == '__main__':
    unittest.main()
