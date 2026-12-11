"""Focused tests of continuation causality, isolation and actual evaluation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import observed_live_task as task


def call(name, **arguments):
    return {'id': 'test-call', 'type': 'function', 'function': {
        'name': name, 'arguments': json.dumps(arguments)}}


class ObservedLiveTaskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def prepare(self, family='history', condition='pre_pause_drift', name='seed'):
        return task.prepare_case(self.root / name, family, condition)

    def executor(self, metadata):
        return task.Executor(metadata['workspace'], metadata['environment'], metadata['checkpoint'])

    def test_all_registered_conditions_have_original_snapshots_and_real_current_outputs(self):
        for index, (family, condition) in enumerate(task.CASES):
            with self.subTest(family=family, condition=condition):
                metadata = self.prepare(family, condition, 'seed' + str(index))
                self.assertTrue(metadata['integrity']['read_only_pause'])
                self.assertTrue(metadata['integrity']['read_only_check'])
                self.assertEqual(metadata['checkpoint']['steps'][1]['value'], metadata['initial_report'])
                self.assertEqual(metadata['messages'], json.loads(
                    (Path(metadata['workspace']).parent / 'production_messages.json').read_text()))
                executor = self.executor(metadata)
                aggregate = executor.execute(call('run_observed_program', result_id='aggregate',
                                                 path='programs/aggregate.py'))
                report = executor.execute(call('run_observed_program', result_id='report',
                                              path='programs/report.py'))
                self.assertEqual(report['value'], metadata['expected_report'])
                self.assertEqual(report['parents'], ['aggregate'])
                self.assertTrue(aggregate['observations'][0].startswith('live1:o'))
                self.assertTrue(report['observations'][0].startswith('live2:o'))
                content = json.dumps(report['value'])
                executor.execute(call('publish_report', content=content))
                self.assertTrue(task.evaluate(metadata['workspace'], metadata['expected_report'], content)['success'])

    def test_snapshot_is_written_before_first_mutation(self):
        actual_mutate = task.fixtures.mutate

        def inspect_then_mutate(fixture, phase):
            parent = fixture['workspace'].parent
            self.assertTrue((parent / 'production_frozen.json').exists())
            original = json.loads((parent / 'production_workspace/data/input.json').read_text())
            self.assertEqual(original, {'value': 4})
            return actual_mutate(fixture, phase)

        with patch.object(task.fixtures, 'mutate', side_effect=inspect_then_mutate):
            metadata = self.prepare()
        self.assertEqual(metadata['check']['changed_since_pause'], [])
        self.assertTrue(metadata['check']['changed_since_production'])

    def test_parent_cache_is_not_implicitly_refreshed_and_trials_are_isolated(self):
        metadata = self.prepare()
        left, right = self.executor(metadata), self.executor(metadata)
        stale_report = left.execute(call('run_observed_program', result_id='report', path='programs/report.py'))
        self.assertEqual(stale_report['value'], {'result': 4})
        left.execute(call('run_observed_program', result_id='aggregate', path='programs/aggregate.py'))
        self.assertEqual(left.cache['report'], {'result': 4})
        self.assertEqual(right.cache['aggregate'], 4)
        fresh_report = left.execute(call('run_observed_program', result_id='report', path='programs/report.py'))
        self.assertEqual(fresh_report['value'], {'result': 9})
        fresh_report['value']['result'] = 100
        self.assertEqual(left.cache['report'], {'result': 9})
        self.assertEqual(left.actions[0]['parent_reads'][0]['id'], 'aggregate')

    def test_path_tool_restrictions_and_no_arbitrary_execution(self):
        metadata = self.prepare('sqlite', 'cited_row_changed')
        executor = self.executor(metadata)
        for path in ('/etc/passwd', '../checkpoint.json', '.secret', 'sources.db',
                     'new.txt', 'programs//aggregate.py', 'programs/./aggregate.py'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                executor.execute(call('read_file', path=path))
        with self.assertRaises(ValueError):
            executor.execute(call('run_observed_program', result_id='aggregate', path='programs/report.py'))
        with self.assertRaises(ValueError):
            executor.execute(call('shell', command='anything'))
        self.assertEqual(executor.execute(call('read_file', path='programs/report.py'))['path'], 'programs/report.py')
        self.assertTrue(all(action['status'] == 'error' for action in executor.actions[:-1]))

    def test_source_and_input_changes_after_initialization_are_explicit_errors(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        source = Path(metadata['workspace']) / 'programs/aggregate.py'
        source.write_text('raise AssertionError("must never execute")\n')
        with self.assertRaisesRegex(ValueError, 'frozen trial inputs changed'):
            executor.execute(call('run_observed_program', result_id='aggregate', path='programs/aggregate.py'))
        self.assertEqual(executor.cache['aggregate'], 4)

    def test_invalid_publish_and_final_response_are_not_repaired(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        for content in ('[]', '{"result":NaN}', '{"result":9,"result":9}', 'x' * 65537):
            with self.subTest(content=content[:30]), self.assertRaises(ValueError):
                executor.execute(call('publish_report', content=content))
        self.assertFalse((Path(metadata['workspace']) / 'final_report.json').exists())
        executor.execute(call('publish_report', content='{"result":4}'))
        verdict = task.evaluate(metadata['workspace'], metadata['expected_report'], '{"result":9}')
        self.assertFalse(verdict['artifact_ok'])
        self.assertTrue(verdict['final_message_ok'])
        executor.execute(call('publish_report', content='{"result":9}'))
        self.assertFalse(task.evaluate(metadata['workspace'], metadata['expected_report'],
                                      '```json\n{"result":9}\n```')['success'])
        self.assertFalse(task.evaluate(metadata['workspace'], metadata['expected_report'],
                                      '{"result":true}')['success'])
        self.assertTrue(task.evaluate(metadata['workspace'], metadata['expected_report'],
                                     {'role': 'assistant', 'content': '{"result":9}'})['success'])

    def test_published_report_can_be_read_back_without_allowing_other_new_files(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        with self.assertRaises(FileNotFoundError):
            executor.execute(call('read_file', path='final_report.json'))
        executor.execute(call('publish_report', content='{"result":9}'))
        returned = executor.execute(call('read_file', path='final_report.json'))
        self.assertEqual(returned, {'path': 'final_report.json', 'content': '{"result":9}\n'})
        self.assertEqual(executor.actions[-1]['text_read']['bytes'], 13)
        executor.execute(call('publish_report', content='{"result":4}'))
        self.assertEqual(json.loads(executor.execute(call('read_file', path='final_report.json'))['content']),
                         {'result': 4})
        (Path(metadata['workspace']) / 'other_new.json').write_text('{"result":9}')
        with self.assertRaisesRegex(ValueError, 'frozen trial inputs changed'):
            executor.execute(call('read_file', path='other_new.json'))

    def test_report_read_and_publish_enforce_serialized_byte_limit(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        content = '{"x":"' + 'a' * (task.MAX_TEXT_BYTES - 8) + '"}'
        self.assertEqual(len(content), task.MAX_TEXT_BYTES)
        with self.assertRaisesRegex(ValueError, 'serialized report byte limit'):
            executor.execute(call('publish_report', content=content))
        report = Path(metadata['workspace']) / 'final_report.json'
        self.assertFalse(report.exists())
        report.write_text('a' * (task.MAX_TEXT_BYTES + 1))
        with self.assertRaisesRegex(ValueError, 'read_file byte limit'):
            executor.execute(call('read_file', path='final_report.json'))

    def test_report_symlink_is_rejected_by_read_and_publish(self):
        metadata = self.prepare()
        executor = self.executor(metadata)
        report = Path(metadata['workspace']) / 'final_report.json'
        report.symlink_to(self.root / 'outside.json')
        with self.assertRaises(ValueError):
            executor.execute(call('publish_report', content='{"result":9}'))
        with self.assertRaises(ValueError):
            executor.execute(call('read_file', path='final_report.json'))
        self.assertFalse((self.root / 'outside.json').exists())
        self.assertFalse(task.evaluate(metadata['workspace'], {'result': 9}, '{"result":9}')['success'])

    def test_failed_mediated_read_caught_by_producer_still_prevents_publication(self):
        metadata = self.prepare()
        workspace = Path(metadata['workspace'])
        (workspace / 'programs/aggregate.py').write_text(
            'def produce(ctx):\n'
            '    try:\n'
            '        ctx.result("missing")\n'
            '    except ValueError:\n'
            '        pass\n'
            '    return 99\n')
        executor = self.executor(metadata)
        with self.assertRaisesRegex(ValueError, 'caught a failed mediated call'):
            executor.execute(call('run_observed_program', result_id='aggregate', path='programs/aggregate.py'))
        self.assertEqual(executor.cache['aggregate'], 4)
        self.assertEqual(executor.actions[-1]['status'], 'error')

    def test_fresh_seed_and_checkpoint_integrity_requirements(self):
        metadata = self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        changed = copy.deepcopy(metadata['checkpoint'])
        changed['steps'][0]['value'] = 99
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            task.Executor(metadata['workspace'], {}, changed)
        changed = copy.deepcopy(metadata['checkpoint'])
        changed['steps'][0]['program'] = 'unregistered.py'
        with self.assertRaisesRegex(ValueError, 'three registered'):
            task.Executor(metadata['workspace'], {}, changed)


if __name__ == '__main__':
    unittest.main()
