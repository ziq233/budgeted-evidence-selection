"""Independent no-model checks of public temporal policy wire projections."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from .projection import GUIDANCE, MODES, TemporalProjection
from .sandbox import SandboxReadAdapter
from block_context.runtime import BlockContextRuntime
from tool_sandbox.common.execution_context import DatabaseNamespace as NS, ExecutionContext, RoleType


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.context = ExecutionContext()
        self.context.add_to_database(NS.SANDBOX, [
            {'sender': RoleType.USER, 'recipient': RoleType.AGENT, 'content': 'Public request.'},
            {'sender': RoleType.SYSTEM, 'recipient': RoleType.USER, 'content': 'HIDDEN_USER_AND_EVALUATOR_CANARY',
             'visible_to': [RoleType.USER]}])
        self.context.add_to_database(NS.CONTACT, [
            {'person_id': 'a', 'name': 'Alice Abbott', 'phone_number': '+14155550101',
             'relationship': 'friend', 'is_self': False},
            {'person_id': 'b', 'name': 'Bob Benton', 'phone_number': '+14155550102',
             'relationship': 'colleague', 'is_self': False}])
        self.adapter = SandboxReadAdapter()
        self.initial = self.adapter.capture(self.context)

    def tearDown(self):
        self.temp.cleanup()

    def messages(self, arguments, call_id='read1'):
        text = self.adapter.evaluate(self.initial, 'search_contacts', arguments).text
        return [
            {'role': 'system', 'content': 'Original public system instructions.'},
            {'role': 'user', 'content': 'Please help with the contacts.'},
            {'role': 'assistant', 'content': 'I will read the contacts.', 'tool_calls': [
                {'id': call_id, 'type': 'function', 'function': {
                    'name': 'search_contacts', 'arguments': json.dumps(arguments)}}]},
            {'role': 'tool', 'tool_call_id': call_id, 'name': 'search_contacts', 'content': text}]

    def projector(self, mode, messages, arguments, call_id='read1'):
        projection = TemporalProjection(self.root/mode, mode)
        projection.record(call_id, 'search_contacts', arguments, messages[-1]['content'], self.initial)
        return projection

    def changed(self):
        contacts = self.context.get_database(NS.CONTACT).with_columns(
            pl.when(pl.col('person_id') == 'a').then(pl.lit('family')).otherwise(pl.col('relationship')).alias('relationship'))
        self.context.update_database(NS.CONTACT, contacts)
        return self.adapter.capture(self.context)

    def test_unchanged_inputs_are_exactly_equal_across_all_three_policies(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        expected = copy.deepcopy(original)
        expected[0]['content'] += '\n\n' + GUIDANCE
        outputs = []
        for mode in MODES:
            projection = self.projector(mode, original, args)
            output = projection.project(original, self.initial)
            self.assertEqual(output, expected)
            outputs.append(output)
        self.assertTrue(all(row == outputs[0] for row in outputs))

    def test_original_messages_and_arguments_are_never_mutated(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        before, args_before = copy.deepcopy(original), copy.deepcopy(args)
        for mode in MODES:
            projection = self.projector(mode, original, args)
            projection.project(original, self.changed())
            self.assertEqual(original, before)
            self.assertEqual(args, args_before)

    def test_assistant_tool_calls_and_untracked_tool_results_are_preserved(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        original += [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'write', 'type': 'function', 'function': {'name': 'modify_contact',
                'arguments': '{"person_id":"a","relationship":"family"}'}}]},
            {'role': 'tool', 'tool_call_id': 'write', 'name': 'modify_contact', 'content': 'None'},
            {'role': 'user', 'content': 'What did the earlier read show?'}]
        for mode in MODES:
            projection = TemporalProjection(self.root/mode, mode)
            projection.record('read1', 'search_contacts', args, original[3]['content'], self.initial)
            output = projection.project(original, self.changed())
            for index, message in enumerate(original):
                if index not in (0, 3):
                    self.assertEqual(output[index], message)
            self.assertEqual(output[3]['tool_call_id'], 'read1')
            self.assertEqual(output[3]['name'], 'search_contacts')

    def test_hidden_context_messages_do_not_enter_projection(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        before = self.context.to_dict(serialize_console=False)
        for mode in MODES:
            projection = self.projector(mode, original, args)
            output = projection.project(original, self.initial)
            self.assertNotIn('HIDDEN_USER_AND_EVALUATOR_CANARY', json.dumps(output))
        self.assertEqual(self.context.to_dict(serialize_console=False), before)

    def test_changed_history_notice_retains_exact_old_body_without_new_values(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('concord_history_notice', original, args)
        current = self.changed()
        output = projection.project(original, current)[3]['content']
        self.assertIn(original[3]['content'], output)
        self.assertIn('[HISTORICAL observation E1', output)
        self.assertIn('a fresh tool call is required', output)
        self.assertNotIn("'relationship': 'family'", output)

    def test_changed_dual_wire_equals_independently_composed_official_strong_baseline(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('temporal_dual', original, args)
        current_snapshot = self.changed()
        current_text = self.adapter.evaluate(current_snapshot, 'search_contacts', args).text
        # Use a separate official runtime, then build the reference wire without
        # calling TemporalProjection._dual or consulting candidate events/content.
        reference = BlockContextRuntime(self.root/'independent_official_reference')
        old = reference.create_immutable_block(original[3]['content'])
        reference.write_file('current.txt', current_text, create=True)
        new = reference.read_file('current.txt')
        self.assertTrue(reference.validate_before_use(old.id).is_valid())
        self.assertTrue(reference.validate_before_use(new.id).is_valid())
        expected = copy.deepcopy(original)
        expected[0]['content'] += '\n\n' + GUIDANCE
        expected[3]['content'] = (
            f'[HISTORICAL observation E1 at event position {self.initial.checkpoint}]\n'
            f'{old.content}\n[CURRENT result for the same query at event position {current_snapshot.checkpoint}]\n{new.content}')
        actual = projection.project(original, current_snapshot)
        self.assertEqual(actual, expected)
        self.assertEqual(json.dumps(actual, ensure_ascii=False), json.dumps(expected, ensure_ascii=False))
        self.assertEqual(projection.counters['strong_concord_exact_equivalence_checks'], 1)

    def test_concord_live_safely_omits_invalid_old_result(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('concord_live', original, args)
        output = projection.project(original, self.changed())[3]['content']
        self.assertIn('[CURRENT CHECK for observation E1]', output)
        self.assertIn('omitted because it may be stale', output)
        self.assertNotIn(original[3]['content'], output)

    def test_empty_query_receives_new_member_in_dual_current(self):
        args = {'person_id': 'new'}
        original = self.messages(args)
        self.assertEqual(original[3]['content'], '[]')
        projection = self.projector('temporal_dual', original, args)
        self.context.add_to_database(NS.CONTACT, [{'person_id': 'new', 'name': 'New Person',
            'phone_number': '+14155550104', 'relationship': 'friend', 'is_self': False}])
        current = self.adapter.capture(self.context)
        output = projection.project(original, current)[3]['content']
        self.assertIn(']\n[]\n[CURRENT result', output)
        self.assertIn("'person_id': 'new'", output)

    def test_repeated_query_has_distinct_immutable_events(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('temporal_dual', original, args)
        current = self.changed()
        new_text = self.adapter.evaluate(current, 'search_contacts', args).text
        second = self.messages(args, call_id='read2')[-2:]
        second[-1]['content'] = new_text
        projection.record('read2', 'search_contacts', args, new_text, current)
        output = projection.project(original + second, current)
        self.assertEqual(len(projection.queries), 1)
        self.assertEqual(len(projection.events), 2)
        self.assertIn('[HISTORICAL observation E1', output[3]['content'])
        self.assertEqual(output[-1]['content'], new_text)
        self.assertEqual(projection.events['read1'].observed_text, original[3]['content'])

    def test_wrong_original_tool_result_and_mutated_history_are_rejected(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('temporal_dual', original, args)
        wrong = copy.deepcopy(original)
        wrong[3]['content'] = 'spoofed result'
        with self.assertRaises(ValueError):
            projection.project(wrong, self.initial)
        other = TemporalProjection(self.root/'other', 'temporal_dual')
        with self.assertRaises(ValueError):
            other.record('wrong', 'search_contacts', args, 'spoofed result', self.initial)
        self.assertEqual(other.events, {})

    def test_duplicate_observation_id_rejected(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('temporal_dual', original, args)
        with self.assertRaises(ValueError):
            projection.record('read1', 'search_contacts', args, original[3]['content'], self.initial)
        self.assertEqual(len(projection.events), 1)

    def test_second_query_failure_does_not_partially_publish_first_query(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('temporal_dual', original, args)
        other_args = {'person_id': 'b'}
        other_text = self.adapter.evaluate(self.initial, 'search_contacts', other_args).text
        projection.record('read2', 'search_contacts', other_args, other_text, self.initial)
        before_files = {path.name: path.read_text() for path in projection.directory.glob('*.txt')}
        before_records = dict(projection.backend.records)
        evaluate = projection.adapter.evaluate
        def fail_second(snapshot, name, arguments):
            if arguments == other_args:
                raise OSError('second query evaluation failed')
            return evaluate(snapshot, name, arguments)
        with patch.object(projection.adapter, 'evaluate', side_effect=fail_second):
            with self.assertRaises(OSError):
                projection.project(original, self.changed())
        self.assertEqual(projection.backend.records, before_records)
        self.assertEqual({path.name: path.read_text() for path in projection.directory.glob('*.txt')}, before_files)
        attempts = projection.adapter.counters['query_attempts']
        with self.assertRaises(RuntimeError) as caught:
            projection.project(original, self.initial)
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(projection.adapter.counters['query_attempts'], attempts)
        self.assertEqual(projection.audit, [])

    def test_materialization_io_failure_cannot_publish_or_continue(self):
        args = {'person_id': 'a'}
        original = self.messages(args)
        projection = self.projector('temporal_dual', original, args)
        other_args = {'person_id': 'b'}
        other_text = self.adapter.evaluate(self.initial, 'search_contacts', other_args).text
        projection.record('read2', 'search_contacts', other_args, other_text, self.initial)
        before_records = dict(projection.backend.records)
        self.context.update_database(NS.CONTACT, self.context.get_database(NS.CONTACT).with_columns(
            pl.lit('family').alias('relationship')))
        snapshot = self.adapter.capture(self.context)
        fail_path = projection.directory / projection._path(projection.events['read2'].view_id)
        original_write = Path.write_text
        def write_or_fail(path, *args, **kwargs):
            if path == fail_path:
                raise OSError('materialization I/O failed')
            return original_write(path, *args, **kwargs)
        with patch.object(Path, 'write_text', new=write_or_fail):
            with self.assertRaises(OSError):
                projection.project(original, snapshot)
        # Partial files are permitted diagnostic artifacts; live records and
        # prompts must not publish, and the failed instance cannot be resumed.
        self.assertEqual(projection.backend.records, before_records)
        self.assertEqual(projection.audit, [])
        attempts = projection.adapter.counters['query_attempts']
        with self.assertRaises(RuntimeError):
            projection.project(original, snapshot)
        self.assertEqual(projection.adapter.counters['query_attempts'], attempts)


if __name__ == '__main__':
    unittest.main()
