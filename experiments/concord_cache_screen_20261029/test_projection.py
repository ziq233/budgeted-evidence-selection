"""No-model validation using real ToolSandbox queries and Concord blocks."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from .projection import CacheRepairProjection, MODES, result_hash
from experiments.concord_temporal.sandbox import SandboxReadAdapter
from block_context.runtime import BlockContextRuntime
from tool_sandbox.common.execution_context import DatabaseNamespace as NS, ExecutionContext, RoleType


class CacheProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.context = ExecutionContext()
        self.context.add_to_database(NS.SANDBOX, [
            {'sender': RoleType.USER, 'recipient': RoleType.AGENT, 'content': 'Public task'},
            {'sender': RoleType.SYSTEM, 'recipient': RoleType.USER,
             'content': 'HIDDEN_GRADING_CANARY', 'visible_to': [RoleType.USER]}])
        self.context.add_to_database(NS.CONTACT, [
            {'person_id': 'a', 'name': 'Alice', 'phone_number': '+14155550101',
             'relationship': 'friend', 'is_self': False},
            {'person_id': 'b', 'name': 'Bob', 'phone_number': '+14155550102',
             'relationship': 'colleague', 'is_self': False}])
        self.adapter = SandboxReadAdapter()
        self.initial = self.adapter.capture(self.context)
        self.arguments = {'person_id': 'a'}
        self.old = self.adapter.evaluate(self.initial, 'search_contacts', self.arguments).text
        self.raw = [{'role': 'system', 'content': 'Public original system'},
                    {'role': 'user', 'content': 'Help with contacts'}] + self.read_messages('read1', self.old)

    def tearDown(self):
        self.temp.cleanup()

    def read_messages(self, identity, text, arguments=None):
        arguments = self.arguments if arguments is None else arguments
        return [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': identity, 'type': 'function', 'function': {
                'name': 'search_contacts', 'arguments': json.dumps(arguments)}}]},
            {'role': 'tool', 'tool_call_id': identity, 'name': 'search_contacts', 'content': text}]

    def projector(self, mode, suffix=''):
        p = CacheRepairProjection(self.root/(mode+suffix), mode, '0123456789abcdef')
        p.record('read1', 'search_contacts', self.arguments, self.old, self.initial)
        return p

    def change(self, relationship='family', identity='a'):
        self.context.update_database(NS.CONTACT, self.context.get_database(NS.CONTACT).with_columns(
            pl.when(pl.col('person_id') == identity).then(pl.lit(relationship))
            .otherwise(pl.col('relationship')).alias('relationship')))
        return self.adapter.capture(self.context)

    @staticmethod
    def update_payload(message):
        return json.loads(message['content'].split('\n', 1)[1])['current_results']

    def test_initial_outputs_identical_and_input_not_mutated(self):
        before = deepcopy(self.raw)
        outputs = [self.projector(mode).project(self.raw, self.initial) for mode in MODES]
        self.assertTrue(all(x == outputs[0] for x in outputs))
        self.assertEqual(self.raw, before)
        self.assertNotIn('HIDDEN_GRADING_CANARY', json.dumps(outputs))

    def test_append_preserves_published_prefix_and_complete_tool_pair(self):
        p = self.projector('append_updates')
        first = p.project(self.raw, self.initial)
        changed = self.change()
        second = p.project(self.raw, changed)
        self.assertEqual(second[:len(first)], first)
        self.assertEqual(second[3], self.raw[3])
        self.assertEqual(len(second), len(first)+1)
        updates = self.update_payload(second[-1])
        expected = self.adapter.evaluate(changed, 'search_contacts', self.arguments).text
        self.assertEqual(updates[0]['current_result'], expected)
        self.assertEqual(updates[0]['result_version'], result_hash(expected))
        extended = self.raw + [{'role': 'assistant', 'content': 'Acknowledged.'},
                               {'role': 'user', 'content': 'Continue.'}]
        third = p.project(extended, replace(changed, checkpoint=99))
        self.assertEqual(third[:len(second)], second)
        self.assertEqual(len(third), len(second)+2)

    def test_no_duplicate_update_on_unchanged_result_or_unrelated_source(self):
        p = self.projector('append_updates')
        first = p.project(self.raw, self.change())
        second = p.project(self.raw, self.change('neighbor', identity='b'))
        self.assertEqual(first, second)
        self.assertEqual(p.counters['appended_query_updates'], 1)

    def test_restore_a_b_a_emits_restored_current_value(self):
        p = self.projector('append_updates')
        p.project(self.raw, self.initial)
        mid = p.project(self.raw, self.change())
        restored = p.project(self.raw, self.change('friend'))
        self.assertEqual(restored[:len(mid)], mid)
        self.assertEqual(self.update_payload(restored[-1])[0]['current_result'], self.old)
        self.assertEqual(p.counters['appended_query_updates'], 2)

    def test_fresh_actual_read_prevents_duplicate_current_update(self):
        p = self.projector('append_updates')
        first = p.project(self.raw, self.initial)
        changed = self.change()
        fresh = self.adapter.evaluate(changed, 'search_contacts', self.arguments).text
        p.record('read2', 'search_contacts', self.arguments, fresh, changed)
        extra = self.read_messages('read2', fresh)
        second = p.project(self.raw+extra, changed)
        self.assertEqual(second, first+extra)
        self.assertEqual(p.counters['appended_query_updates'], 0)

    def test_duplicate_query_observations_get_one_update(self):
        p = self.projector('append_updates')
        p.record('read2', 'search_contacts', self.arguments, self.old, self.initial)
        raw = self.raw + self.read_messages('read2', self.old)
        p.project(raw, self.initial)
        output = p.project(raw, self.change())
        self.assertEqual(len(self.update_payload(output[-1])), 1)

    def test_strong_dual_is_exact_official_history_plus_current(self):
        p = self.projector('strong_dual')
        changed = self.change()
        expected_text = self.adapter.evaluate(changed, 'search_contacts', self.arguments).text
        reference = BlockContextRuntime(self.root/'independent')
        old = reference.create_immutable_block(self.old)
        reference.write_file('current.txt', expected_text, create=True)
        fresh = reference.read_file('current.txt')
        self.assertTrue(reference.validate_before_use(fresh.id).is_valid())
        output = p.project(self.raw, changed)[3]['content']
        self.assertIn(old.content, output)
        self.assertTrue(output.endswith(fresh.content))
        self.assertIn(result_hash(fresh.content), output)

    def test_strong_dual_current_tag_does_not_change_with_event_clock(self):
        p = self.projector('strong_dual')
        changed = self.change()
        first = p.project(self.raw, changed)
        second = p.project(self.raw, replace(changed, checkpoint=500))
        self.assertEqual(first, second)

    def test_current_only_stock_uses_official_safe_omission(self):
        p = self.projector('stock_concord')
        output = p.project(self.raw, self.change())
        self.assertIn('omitted because it may be stale', output[3]['content'])
        self.assertEqual(len(output), len(self.raw))

    def test_incomplete_tool_group_is_rejected_and_failure_latches(self):
        p = self.projector('append_updates')
        with self.assertRaises(ValueError):
            p.project(self.raw[:-1], self.initial)
        with self.assertRaises(RuntimeError):
            p.project(self.raw, self.initial)
        self.assertFalse(p.projected_history)

    def test_rewritten_or_truncated_raw_history_is_rejected(self):
        for index, changed in enumerate((self.raw[:-2], deepcopy(self.raw))):
            p = self.projector('append_updates', str(index))
            p.project(self.raw, self.initial)
            if index:
                changed[1]['content'] = 'Modified earlier user message'
            with self.assertRaises(ValueError):
                p.project(changed, self.initial)

    def test_source_failure_cannot_publish_or_resume(self):
        p = self.projector('append_updates')
        first = p.project(self.raw, self.initial)
        with patch.object(p.adapter, 'evaluate', side_effect=OSError('Unavailable source')):
            with self.assertRaises(OSError):
                p.project(self.raw, self.change())
        self.assertEqual(p.projected_history, first)
        with self.assertRaises(RuntimeError):
            p.project(self.raw, self.initial)

    def test_empty_query_can_become_nonempty_without_gold_or_filtering(self):
        args = {'person_id': 'new'}
        p = CacheRepairProjection(self.root/'new', 'append_updates', '0123456789abcdef')
        text = self.adapter.evaluate(self.initial, 'search_contacts', args).text
        p.record('empty', 'search_contacts', args, text, self.initial)
        raw = self.raw[:2]+self.read_messages('empty', text, args)
        p.project(raw, self.initial)
        self.context.add_to_database(NS.CONTACT, [{'person_id': 'new', 'name': 'New Person',
            'phone_number': '+14155550104', 'relationship': 'friend', 'is_self': False}])
        output = p.project(raw, self.adapter.capture(self.context))
        self.assertIn("'person_id': 'new'", self.update_payload(output[-1])[0]['current_result'])
        self.assertNotIn('HIDDEN_GRADING_CANARY', json.dumps(output))


if __name__ == '__main__':
    unittest.main()
