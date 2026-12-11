"""Boundary tests for approved dependency replay, not model/token outcomes."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import observed_live_task as task
from experiments.session_revalidation import observed_resume
from experiments.session_revalidation import resume_execution_plan as replay


def call(name, **arguments):
    return {'id': 'test-plan-call', 'type': 'function', 'function': {
        'name': name, 'arguments': json.dumps(arguments)}}


def approvals(metadata):
    return {s['id']: {'path': s['program'], 'sha256': hashlib.sha256(
        (Path(metadata['workspace']) / s['program']).read_bytes()).hexdigest(),
        'effects': 'read_only'} for s in metadata['checkpoint']['steps']}


class ResumeExecutionPlanTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def prepare(self, family='history', condition='pre_pause_drift', name='seed'):
        return task.prepare_case(self.root / name, family, condition)

    def executor(self, metadata, **kwargs):
        return replay.PlanExecutor(metadata['workspace'], metadata['environment'],
            metadata['checkpoint'], metadata['check'], approvals(metadata), **kwargs)

    def recheck(self, metadata):
        metadata['check'] = observed_resume.check(metadata['workspace'], metadata['checkpoint'],
            metadata['messages'], environment=metadata['environment'], hmac_key=task.HMAC_KEY)

    def test_six_registered_fixtures_produce_current_results_without_publication(self):
        for index, (family, condition) in enumerate(task.CASES):
            with self.subTest(family=family, condition=condition):
                metadata = self.prepare(family, condition, 'seed' + str(index))
                executor = self.executor(metadata)
                before = task.fixtures.tree(Path(metadata['workspace']))
                result = executor.execute(call('run_resume_plan', goal_id='report'))
                self.assertEqual(set(result), {'goal_id', 'value', 'executed_result_ids'})
                self.assertEqual(result['value'], metadata['expected_report'])
                self.assertEqual(result['executed_result_ids'], metadata['check']['affected_results'])
                self.assertEqual(before, task.fixtures.tree(Path(metadata['workspace'])))
                self.assertFalse((Path(metadata['workspace']) / 'final_report.json').exists())
                self.assertEqual(executor.actions[0]['status'], 'ok')
                children = executor.actions[0]['child_action_indices']
                self.assertEqual(len(children), len(result['executed_result_ids']))
                for child in children:
                    self.assertEqual(executor.actions[child]['name'], 'run_observed_program')
                    self.assertTrue(executor.actions[child]['observations'])
                self.assertEqual(executor.actions[0]['receipt_cost'], executor.cost)

    def test_unchanged_goal_needs_no_execution_or_receipt_reads(self):
        metadata = self.prepare('control', 'unchanged')
        executor = self.executor(metadata)
        result = executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(result['executed_result_ids'], [])
        self.assertEqual(result['value'], metadata['initial_report'])
        self.assertEqual(executor.cost['observe_calls'], 0)
        self.assertEqual(executor._run_sequence, 0)
        self.assertEqual(len(executor.actions), 1)

    def test_only_affected_goal_runs_when_ancestors_are_unchanged(self):
        metadata = self.prepare('control', 'unchanged')
        path = Path(metadata['workspace']) / 'programs/report.py'
        path.write_text(path.read_text() + '\n# changed comment\n')
        self.recheck(metadata)
        executor = self.executor(metadata)
        result = executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(result['executed_result_ids'], ['report'])
        self.assertEqual(executor.actions[1]['parent_reads'][0]['id'], 'aggregate')
        self.assertEqual(executor.cache['side'], metadata['checkpoint']['steps'][2]['value'])

    def test_graph_is_generic_and_plan_uses_recorded_topological_order(self):
        workspace = self.root / 'graph'
        (workspace / 'programs').mkdir(parents=True)
        (workspace / 'data').mkdir()
        (workspace / 'data/x.txt').write_text('2')
        sources = {
            'base': "def produce(ctx):\n    return int(ctx.read_text('data/x.txt'))\n",
            'left': "def produce(ctx):\n    return ctx.result('base') + 3\n",
            'right': "def produce(ctx):\n    return ctx.result('base') * 2\n",
            'goal': "def produce(ctx):\n    return {'n': ctx.result('right') + ctx.result('left')}\n",
            'unused': "def produce(ctx):\n    return 999\n",
        }
        recorder = observed_resume.Recorder(workspace, environment={}, hmac_key=task.HMAC_KEY)
        for identifier, source in sources.items():
            path = 'programs/' + identifier + '.py'
            (workspace / path).write_text(source)
            recorder.run(identifier, path)
        checkpoint = recorder.pause(['goal'])
        (workspace / 'data/x.txt').write_text('5')
        checked = observed_resume.check(workspace, checkpoint, recorder.messages,
            environment={}, hmac_key=task.HMAC_KEY)
        metadata = {'workspace': str(workspace), 'checkpoint': checkpoint,
                    'check': checked, 'environment': {}}
        executor = self.executor(metadata)
        result = executor.execute(call('run_resume_plan', goal_id='goal'))
        self.assertEqual(result, {'goal_id': 'goal', 'value': {'n': 18},
                                 'executed_result_ids': ['base', 'left', 'right', 'goal']})
        self.assertEqual(executor.cache['unused'], 999)

    def test_missing_or_non_readonly_approval_is_rejected(self):
        metadata = self.prepare()
        for mutation in ('missing', 'write', 'wrong_path', 'malformed_hash'):
            allowed = approvals(metadata)
            if mutation == 'missing':
                allowed.pop('side')
            elif mutation == 'write':
                allowed['aggregate']['effects'] = 'writes_files'
            elif mutation == 'wrong_path':
                allowed['aggregate']['path'] = 'programs/report.py'
            else:
                allowed['aggregate']['sha256'] = 'x' * 64
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                replay.plan(metadata['checkpoint'], metadata['check'], allowed)

    def test_historical_path_does_not_approve_changed_current_source(self):
        metadata = self.prepare()
        allowed = approvals(metadata)
        (Path(metadata['workspace']) / 'programs/aggregate.py').write_text(
            'raise AssertionError("unapproved source must not execute")\n')
        with self.assertRaisesRegex(ValueError, 'explicit approval'):
            replay.PlanExecutor(metadata['workspace'], metadata['environment'],
                metadata['checkpoint'], metadata['check'], allowed)

    def test_inputs_changed_after_approval_fail_without_execution(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        (Path(metadata['workspace']) / 'data/input.json').write_text('{"value":20}')
        with self.assertRaisesRegex(ValueError, 'frozen trial inputs changed'):
            executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(executor._run_sequence, 0)
        self.assertEqual(executor.actions[-1]['status'], 'error')

    def test_new_parent_read_is_rejected_before_value_access_even_when_caught(self):
        metadata = self.prepare()
        (Path(metadata['workspace']) / 'programs/aggregate.py').write_text(
            'def produce(ctx):\n'
            '    try:\n'
            '        ctx.result("side")\n'
            '    except ValueError:\n'
            '        pass\n'
            '    return 99\n')
        self.recheck(metadata)
        executor = self.executor(metadata)
        with self.assertRaisesRegex(ValueError, 'caught a failed mediated call'):
            executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(executor.cache['aggregate'], 4)
        self.assertEqual(executor.actions[1]['parent_reads'], [])
        self.assertEqual(executor.cost['parent_reads'], 0)
        self.assertEqual(executor.actions[0]['status'], 'error')
        self.assertEqual(executor.actions[1]['status'], 'error')

    def test_removed_parent_edge_prevents_cache_commit(self):
        metadata = self.prepare('control', 'unchanged')
        (Path(metadata['workspace']) / 'programs/report.py').write_text(
            'def produce(ctx):\n    return {"result": 99}\n')
        self.recheck(metadata)
        executor = self.executor(metadata)
        with self.assertRaisesRegex(ValueError, 'parent dependencies changed'):
            executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(executor.cache['report'], metadata['initial_report'])

    def test_batch_budget_is_shared_and_failure_blocks_retry_and_publication(self):
        metadata = self.prepare()
        executor = self.executor(metadata, limits={'files': 4})
        with self.assertRaises(ValueError):
            executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(executor.cache['aggregate'], 9)
        self.assertEqual(executor.cache['report'], metadata['initial_report'])
        self.assertEqual(executor.actions[1]['status'], 'ok')
        self.assertEqual(executor.actions[2]['status'], 'error')
        old_cost = executor.cost
        for tool in (call('run_resume_plan', goal_id='report'),
                     call('publish_report', content='{"result":9}')):
            with self.assertRaisesRegex(ValueError, 'closed after prior failure'):
                executor.execute(tool)
        self.assertEqual(executor.cost, old_cost)
        self.assertFalse((Path(metadata['workspace']) / 'final_report.json').exists())

    def test_mediated_tool_failure_does_not_return_a_cached_goal(self):
        metadata = self.prepare()
        (Path(metadata['workspace']) / 'data/input.json').write_text('invalid JSON')
        self.recheck(metadata)
        executor = self.executor(metadata)
        with self.assertRaises(ValueError):
            executor.execute(call('run_resume_plan', goal_id='report'))
        self.assertEqual(executor.cache['aggregate'], 4)
        self.assertEqual(executor.actions[0]['status'], 'error')
        self.assertEqual(executor.actions[1]['status'], 'error')
        self.assertFalse((Path(metadata['workspace']) / 'final_report.json').exists())

    def test_batch_rejects_non_goal_and_extra_fields_and_records_failure(self):
        for index, arguments in enumerate(({'goal_id': 'side'},
                                           {'goal_id': 'report', 'path': 'anything'})):
            metadata = self.prepare(name='seed' + str(index))
            executor = self.executor(metadata)
            with self.assertRaises(ValueError):
                executor.execute({'name': 'run_resume_plan', 'arguments': arguments})
            self.assertEqual(executor.cost['observe_calls'], 0)
            self.assertEqual(executor.actions[0]['status'], 'error')

    def test_plan_rejects_broken_topology_scope_and_incomplete_impact(self):
        metadata = self.prepare()
        for mutation in ('topology', 'scope', 'impact'):
            checkpoint, checked = copy.deepcopy(metadata['checkpoint']), copy.deepcopy(metadata['check'])
            if mutation == 'topology':
                checkpoint['steps'][0]['parents'] = ['report']
            elif mutation == 'scope':
                checked['scope']['selected_results'] = ['report']
            else:
                checked['affected_results'] = ['aggregate']
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                replay.plan(checkpoint, checked, approvals(metadata))

    def test_existing_three_tools_remain_usable_and_publication_stays_explicit(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        self.assertIn('content', executor.execute(call('read_file', path='programs/aggregate.py')))
        executor.execute(call('run_observed_program', result_id='aggregate', path='programs/aggregate.py'))
        result = executor.execute(call('run_observed_program', result_id='report', path='programs/report.py'))
        self.assertEqual(result['value'], metadata['expected_report'])
        self.assertFalse((Path(metadata['workspace']) / 'final_report.json').exists())
        executor.execute(call('publish_report', content=json.dumps(result['value'])))
        self.assertTrue(task.evaluate(metadata['workspace'], metadata['expected_report'],
                                     json.dumps(result['value']))['success'])

    def test_export_restore_reuses_actual_execution_without_replay_or_cost(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        result = executor.execute(call('run_resume_plan', goal_id='report'))
        state = executor.export_state()
        copied = self.root / 'copied-workspace'
        shutil.copytree(metadata['workspace'], copied)
        restored_metadata = dict(metadata, workspace=str(copied))
        restored = self.executor(restored_metadata)
        with patch.object(task.Executor, '_run', side_effect=AssertionError('must not replay')):
            restored.restore_state(json.loads(json.dumps(state)))
        self.assertEqual(dict(restored.cache), dict(executor.cache))
        self.assertEqual(restored.actions, executor.actions)
        self.assertIs(restored.trace, restored.actions)
        self.assertEqual(restored.cost, executor.cost)
        self.assertEqual(restored._run_sequence, executor._run_sequence)
        self.assertFalse((copied / 'final_report.json').exists())
        restored.execute(call('publish_report', content=json.dumps(result['value'])))
        self.assertTrue(task.evaluate(copied, metadata['expected_report'], json.dumps(result['value']))['success'])
        self.assertEqual(restored.cost, executor.cost)

    def test_restore_rejects_corrupt_cache_even_with_recomputed_snapshot_checksum(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        executor.execute(call('run_resume_plan', goal_id='report'))
        original = executor.export_state()
        for mutation in ('checksum', 'changed_cache', 'untouched_cache', 'approval'):
            state = copy.deepcopy(original)
            if mutation == 'checksum':
                state['cost']['observe_calls'] += 1
            elif mutation == 'changed_cache':
                state['cache']['report'] = {'result': 100}
            elif mutation == 'untouched_cache':
                state['cache']['side'] = 'not historical'
            else:
                state['plan_sha256'] = '0' * 64
            if mutation != 'checksum':
                state.pop('sha256')
                state['sha256'] = task._sha(state)
            fresh = self.executor(metadata)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                fresh.restore_state(state)
            self.assertEqual(fresh.actions, [])
            self.assertEqual(fresh._run_sequence, 0)

    def test_export_rejects_failed_or_published_trial_and_restore_requires_fresh(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        executor.execute(call('run_resume_plan', goal_id='report'))
        state = executor.export_state()
        with self.assertRaisesRegex(ValueError, 'fresh executor'):
            executor.restore_state(state)
        executor.execute(call('publish_report', content='{"result":9}'))
        with self.assertRaisesRegex(ValueError, 'published trials'):
            executor.export_state()
        failed_metadata = self.prepare(name='failed')
        failed = self.executor(failed_metadata, limits={'files': 0})
        with self.assertRaises(ValueError):
            failed.execute(call('run_resume_plan', goal_id='report'))
        with self.assertRaisesRegex(ValueError, 'successful executor'):
            failed.export_state()


if __name__ == '__main__':
    unittest.main()
