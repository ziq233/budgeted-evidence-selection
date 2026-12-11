"""Real local A/B tools with explicitly scripted clients; no network or model tokens."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agentip.config import Config, ROOT
from agentip.runtime import Experiment, fork_run
from agentip.continuation_runtime import ContinuationExperiment
from agentip.eee.v4.checkpoint import capture_task
from agentip.eee.v4.dependencies import analyze_script
from agentip.eee.v4.session import TaskSession
from agentip.eee.v4.protocol import publication_key
from agentip.eee.v4.commands import metadata_observation
from test_inline_inspection import WALK
from agentip.tools import ToolExecutor

CONFIG = Config('offline-test', 'https://offline.invalid/v1', 'scripted-client', True, 5, 12, 20, [])
A, B = ROOT / '.venv-a/bin/python', ROOT / '.venv-b/bin/python'


def tool(name, **arguments):
    return {'id': 'fixture-call', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}


def response(action=None, content='完成。'):
    return {'choices': [{'message': {'role': 'assistant', 'content': None if action else content,
        **({'tool_calls': [action]} if action else {})}, 'finish_reason': 'tool_calls' if action else 'stop'}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}


class ScriptedClient:
    def __init__(self, actions):
        self.actions, self.requests = iter(actions), []

    def complete(self, messages, tools):
        self.requests.append(deepcopy(messages))
        return response(next(self.actions))


class ResultConsumer:
    """Deterministic API consumer, not a simulation of real LLM behavior or savings."""
    def __init__(self):
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append(deepcopy(messages))
        packet, artifact, calls = None, None, {}
        for message in messages:
            if message['role'] == 'assistant':
                calls.update({call['id']: call for call in message.get('tool_calls') or []})
            if message['role'] == 'user' and '程序已完成本次恢复检查' in message['content']:
                packet = json.loads(message['content'].split('\n')[-1])
            elif message['role'] == 'tool':
                result = json.loads(message['content'])
                if 'continuation_evidence' in result:
                    packet = result['continuation_evidence']
                elif 'content' in result:
                    call = calls[message['tool_call_id']]['function']
                    if call['name'] == 'read_file' and json.loads(call['arguments'])['path'] == 'incident_summary.json':
                        artifact = json.loads(result['content'])
        if packet['ready_commands']:
            return response(tool('run_command', argv=packet['ready_commands'][0]['argv']))
        if not packet['verification']['passed']:
            raise AssertionError('Fixture received a rejected result')
        summary = packet['verification'].get('summary') or artifact
        if summary is None:
            return response(tool('read_file', path=packet['verification']['output']))
        return response(content=json.dumps(summary, ensure_ascii=False))


def make_seed(root, task='sharded', pause='a', read_inputs=False):
    examples = ROOT / ('examples/sharded_resume' if task == 'sharded' else 'examples/log_resume')
    scripts = ['extract_a.py', 'extract_b.py', 'merge_errors.py'] if task == 'sharded' else ['build_index.py', 'query_errors.py']
    inputs = scripts + (['part_a.jsonl', 'part_b.jsonl'] if task == 'sharded' else ['requests.jsonl'])
    actions = [tool('read_file', path=name) for name in scripts]
    if read_inputs:
        actions += [tool('read_file', path=name) for name in inputs if name.endswith('.jsonl')]
    actions.append(tool('run_command', argv=['python', scripts[0]]))
    if task == 'sharded' and pause == 'b':
        actions.append(tool('run_command', argv=['python', scripts[1]]))
    pause_file = ('artifacts/b.json' if pause == 'b' else 'artifacts/a.json') if task == 'sharded' else 'index/events.sqlite3'
    Experiment(CONFIG, root, ScriptedClient(actions)).start('seed', A, (examples / 'task.md').read_text(),
        [examples / name for name in inputs], pause_after_file=pause_file)
    seed = root / 'seed'
    state = json.loads((seed / 'checkpoint.json').read_text())
    return capture_task(state, seed / 'workspace')


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='agentip-task-')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.capture = make_seed(self.root)
        self.workspace = self.fork('trial')

    def fork(self, name, moved=True):
        fork_run(self.root, 'seed', name)
        workspace = self.root / name / 'workspace'
        if moved:
            (workspace / 'mounts/recovered').mkdir(parents=True)
            shutil.move(workspace / 'artifacts/a.json', workspace / 'mounts/recovered/part.json')
        return workspace

    def session(self, workspace=None):
        return TaskSession(self.capture, workspace or self.workspace, B, ['.'], 'sharded-errors-v1')

    def execute(self, session, argv):
        invocation = tool('run_command', argv=argv)
        session.before_tool(invocation)
        result = ToolExecutor(B, session.workspace, 20).execute(invocation)
        self.assertTrue(result['ok'], result)
        session.record_result(invocation, result)
        return session.refresh('after_tool')

    def finish(self, session):
        session.prepare()
        self.execute(session, ['python', 'extract_b.py'])
        return self.execute(session, ['python', 'merge_errors.py', '--left', 'mounts/recovered/part.json'])

    def test_graph_and_multiple_pending_stages(self):
        self.assertEqual(self.capture['steps']['merge_errors.py']['depends_on'], ['extract_a.py', 'extract_b.py'])
        receipt = self.session().prepare()
        self.assertEqual(receipt['pending_steps'], ['extract_b.py', 'merge_errors.py'])
        self.assertEqual(receipt['ready_commands'], [{'stage': 'extract_b.py', 'argv': ['python', 'extract_b.py']}])
        self.assertIsNone(receipt['verification'])

    def test_progress_provenance_and_parameter_mapping(self):
        session = self.session()
        session.prepare()
        receipt = self.execute(session, ['python', 'extract_b.py'])
        self.assertEqual(receipt['ready_commands'][0]['argv'],
                         ['python', 'merge_errors.py', '--left', 'mounts/recovered/part.json'])
        self.assertEqual(receipt['completed_steps'][1]['evidence'], 'executed_after_resume')
        self.assertIsNotNone(session.completed['extract_b.py']['bindings'])

    def test_summary_cache_and_changed_output(self):
        session = self.session()
        first = self.finish(session)
        self.assertTrue(first['verification']['passed'])
        summary = first['verification']['summary']
        self.assertEqual(summary['total_errors'], 6)
        self.assertEqual(next(row for row in summary['services'] if row['service'] == 'checkout')['mean_duration_ms'], 733.33)
        key = publication_key(session)
        for _ in range(3):
            receipt = session.refresh('unchanged')
            self.assertEqual(publication_key(session), key)
        self.assertEqual(receipt['verifier_runs'], 1)
        self.assertGreaterEqual(receipt['verifier_reuses'], 3)
        output = self.workspace / 'incident_summary.json'
        wrong = json.loads(output.read_text())
        wrong['total_errors'] = 999
        output.write_text(json.dumps(wrong))
        changed = session.refresh('external_output_change')
        self.assertIsNone(changed['verification'])
        self.assertIn('completed_stage_bindings_changed:merge_errors.py', changed['blocked'])
        self.assertEqual(json.loads(output.read_text())['total_errors'], 999)

    def test_same_evidence_serves_a_result_consumer_without_reading_output(self):
        counts = {}
        for mode in ('status', 'full'):
            self.fork(mode)
            client = ResultConsumer()
            result = ContinuationExperiment(CONFIG, self.root, client).resume_task(mode, B, self.capture,
                ['.'], 'sharded-errors-v1', mode)
            self.assertTrue(result['task_verified'])
            counts[mode] = (result['segment']['model_calls'], result['segment']['tool_calls'])
            final = json.loads((self.root / mode / 'answer.md').read_text())
            self.assertEqual(final['total_errors'], 6)
            events = [json.loads(line) for line in (self.root / mode / 'events.jsonl').read_text().splitlines()]
            resumed = [event for event in events if event['kind'] == 'task_evidence_delivered']
            self.assertEqual(len(resumed), 2)
            self.assertEqual(result['segment']['verifier_runs'], 1)
        self.assertEqual(counts, {'status': (4, 3), 'full': (3, 2)})

    def test_offline_consumer_accepts_a_history_containing_jsonl_reads(self):
        other = self.root / 'extra-log'
        other.mkdir()
        capture = make_seed(other, task='log', read_inputs=True)
        fork_run(other, 'seed', 'trial')
        client = ResultConsumer()
        result = ContinuationExperiment(CONFIG, other, client).resume_task('trial', B, capture,
            ['.'], 'log-summary-v1')
        self.assertTrue(result['task_verified'])
        self.assertEqual(result['segment']['model_calls'], 2)

    def test_external_input_and_source_changes_revoke_evidence(self):
        session = self.session()
        session.prepare()
        self.finish(session)
        for name in ('part_a.jsonl', 'merge_errors.py'):
            path = self.workspace / name
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            receipt = session.refresh('external_change')
            self.assertIn('protected_file_changed:' + name, receipt['blocked'])
            self.assertIsNone(receipt['verification'])
            self.assertEqual(receipt['ready_commands'], [])
            path.write_bytes(original)

    def test_new_shard_is_bound_to_its_execution(self):
        session = self.session()
        session.prepare()
        self.execute(session, ['python', 'extract_b.py'])
        path = self.workspace / 'artifacts/b.json'
        path.write_text(path.read_text() + '\n')
        receipt = session.refresh('external_new_shard_change')
        self.assertIn('completed_stage_bindings_changed:extract_b.py', receipt['blocked'])
        self.assertIsNone(receipt['verification'])

    def test_ambiguous_relocation_is_an_error(self):
        shutil.copy2(self.workspace / 'mounts/recovered/part.json', self.workspace / 'duplicate.json')
        with self.assertRaisesRegex(ValueError, 'found 2'):
            self.session().prepare()

    def test_failed_tool_is_preserved_and_final_requires_verification(self):
        client = ScriptedClient([tool('run_command', argv=['ls', 'missing-directory']), None])
        with self.assertRaisesRegex(RuntimeError, 'before all stages'):
            ContinuationExperiment(CONFIG, self.root, client).resume_task('trial', B, self.capture,
                ['.'], 'sharded-errors-v1')
        events = [json.loads(line) for line in (self.root / 'trial/events.jsonl').read_text().splitlines()]
        failed = [e for e in events if e['kind'] == 'tool_result' and not e['result']['ok']]
        self.assertEqual(len(failed), 1)
        self.assertNotEqual(failed[0]['result']['exit_code'], 0)
        self.assertIn('missing-directory', failed[0]['result']['stderr'])
        self.assertEqual(len(client.requests), 2)
        self.assertFalse((self.root / 'trial/answer.md').exists())

    def test_local_import_identity_and_unknown_are_retained(self):
        source = self.root / 'seed/workspace'
        (source / 'helper.py').write_text('SETTING = 1\n')
        script = source / 'merge_errors.py'
        script.write_text('import helper\n' + script.read_text())
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        capture = capture_task(state, source)
        self.assertIn('helper.py', capture['protected_files'])
        self.assertTrue(any('local_import_effects_not_resolved' in item for item in capture['unknown']))
        workspace = self.fork('helper-trial', moved=False)
        (workspace / 'helper.py').write_text('SETTING = 2\n')
        receipt = TaskSession(capture, workspace, B, ['.'], 'sharded-errors-v1').prepare()
        self.assertIn('protected_file_changed:helper.py', receipt['blocked'])

    def test_non_python_historical_effects_are_unknown(self):
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        invocation = tool('run_command', argv=['sh', '-c', 'true'])
        state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [invocation]},
            {'role': 'tool', 'tool_call_id': invocation['id'], 'content': json.dumps({'ok': True})}]
        capture = capture_task(state, self.root / 'seed/workspace')
        self.assertTrue(any('opaque_historical_command' in item for item in capture['unknown']))

    def test_direct_listing_is_historical_observation_not_task_evidence(self):
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        invocation = tool('run_command', argv=['ls', '-laR', '.'])
        result = ToolExecutor(A, self.root / 'seed/workspace', 20).execute(invocation)
        self.assertTrue(result['ok'])
        state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [invocation]},
            {'role': 'tool', 'tool_call_id': invocation['id'], 'content': json.dumps(result)}]
        capture = capture_task(state, self.root / 'seed/workspace')
        self.assertEqual(capture['unknown'], [])
        self.assertEqual(len(capture['steps']), 3)
        observation = capture['historical_observations'][0]
        self.assertFalse(observation['reusable_after_resume'])
        for argv in (['sh', '-c', 'ls .'], ['./ls', '.'], ['ls', '/tmp'], ['ls', '--unknown']):
            self.assertIsNone(metadata_observation(argv, {'ok': True, 'executed_argv': argv}, self.workspace))
        self.assertIsNone(metadata_observation(['ls', '.'], {'ok': True}, self.workspace))

    def test_direct_metadata_queries_and_unsupported_forms(self):
        for argv in (['pwd'], ['pwd', '-P'], ['which', 'python'], ['which', '-a', 'python', 'python3']):
            invocation = tool('run_command', argv=argv)
            result = ToolExecutor(B, self.workspace, 20).execute(invocation)
            self.assertTrue(result['ok'], result)
            observation = metadata_observation(argv, result, self.workspace)
            self.assertIsNotNone(observation)
            self.assertFalse(observation['reusable_after_resume'])
        for argv in (['pwd', '--unsupported'], ['./pwd'], ['which', '/tmp/python'], ['which', '--version']):
            self.assertIsNone(metadata_observation(argv, {'ok': True, 'executed_argv': argv}, self.workspace))

    def test_inline_inspections_are_observations_with_version_bound_reads(self):
        source = self.root / 'seed/workspace'
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        for code in (WALK, "print(open('part_a.jsonl', encoding='utf-8').read()); print(open('part_b.jsonl').read())"):
            invocation = tool('run_command', argv=['python3', '-c', code])
            result = ToolExecutor(A, source, 20).execute(invocation)
            self.assertTrue(result['ok'], result)
            state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [invocation]},
                {'role': 'tool', 'tool_call_id': invocation['id'], 'content': json.dumps(result)}]
        capture = capture_task(state, source)
        self.assertEqual(capture['unknown'], [])
        self.assertEqual(len(capture['steps']), 3)
        observations = [item for item in capture['historical_observations'] if item['kind'] == 'inline_read_only']
        self.assertEqual(len(observations), 2)
        self.assertEqual(observations[1]['files'], ['part_a.jsonl', 'part_b.jsonl'])
        self.assertTrue(all(not observation['reusable_after_resume'] for observation in observations))
        session = TaskSession(capture, self.workspace, B, ['.'], 'sharded-errors-v1')
        session.prepare()
        invocation = tool('run_command', argv=['python3', '-c', WALK])
        session.before_tool(invocation)
        result = ToolExecutor(B, self.workspace, 20).execute(invocation)
        session.record_result(invocation, result)
        receipt = session.refresh('inline_read_only_inspection')
        self.assertEqual(receipt['unknown'], [])
        self.assertEqual(receipt['pending_steps'], ['extract_b.py', 'merge_errors.py'])
        self.assertEqual(len(receipt['completed_steps']), 1)

    def test_opaque_resumed_process_cannot_confirm_completion(self):
        session = self.session()
        session.prepare()
        invocation = tool('run_command', argv=['sh', '-c', 'true'])
        session.before_tool(invocation)
        result = ToolExecutor(B, self.workspace, 20).execute(invocation)
        self.assertTrue(result['ok'])
        session.record_result(invocation, result)
        receipt = session.refresh('after_opaque_command')
        self.assertTrue(any('opaque_resumed_command' in item for item in receipt['unknown']))
        self.assertEqual(receipt['ready_commands'], [])
        self.assertIsNone(receipt['verification'])

    def test_resolved_json_load_does_not_hide_unknown_loads(self):
        valid = analyze_script('import json\nwith open("data.json") as handle:\n    rows = json.load(handle)', 'read.py')
        self.assertEqual(valid['unknown'], [])
        other = analyze_script('import pickle\nwith open("data.json") as handle:\n    rows = pickle.load(handle)', 'read.py')
        self.assertTrue(any('unsupported_io_call' in item for item in other['unknown']))

    def test_sqlite_sidecar_and_original_history_binding(self):
        other = self.root / 'log'
        other.mkdir()
        capture = make_seed(other, task='log')
        fork_run(other, 'seed', 'trial')
        workspace = other / 'trial/workspace'
        (workspace / 'index/events.sqlite3-wal').write_bytes(b'uncheckpointed')
        receipt = TaskSession(capture, workspace, B, ['.'], 'log-summary-v1').prepare()
        self.assertTrue(any('sqlite_sidecar' in item for item in receipt['blocked']))
        tampered = deepcopy(self.capture)
        tampered['history_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'exact history'):
            ContinuationExperiment(CONFIG, self.root, ScriptedClient([])).resume_task('trial', B,
                tampered, ['.'], 'sharded-errors-v1')


if __name__ == '__main__':
    unittest.main()
