"""No-model contract tests against the original ToolSandbox execution path."""
import code
import copy
from dataclasses import FrozenInstanceError
import json
import unittest

from .sandbox import (SandboxReadAdapter, observe_public_calls, query_key,
                      search_contacts, search_messages)

from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from tool_sandbox.common.execution_context import (
    DatabaseNamespace as NS, ExecutionContext, RoleType, get_current_context, new_context,
)
from tool_sandbox.common.message_conversion import Message, openai_tool_call_to_python_code
from tool_sandbox.common.tool_conversion import convert_to_openai_tools
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.roles.execution_environment import respond_to_single_message
from tool_sandbox.scenarios.multiple_user_turn_scenarios import named_multiple_user_turn_scenarios


class SandboxReadTest(unittest.TestCase):
    def setUp(self):
        self.context = ExecutionContext()
        self.context.add_to_database(NS.SANDBOX, [
            {'sender': RoleType.USER, 'recipient': RoleType.AGENT, 'content': 'A public request.'},
            {'sender': RoleType.SYSTEM, 'recipient': RoleType.USER, 'content': 'HIDDEN_USER_CANARY',
             'visible_to': [RoleType.USER]}])
        self.context.add_to_database(NS.CONTACT, [
            {'person_id': 'a', 'name': 'Alice Abbott', 'phone_number': '+14155550101',
             'relationship': 'friend', 'is_self': False},
            {'person_id': 'b', 'name': 'Alice Benton', 'phone_number': '+14155550102',
             'relationship': 'friend', 'is_self': False},
            {'person_id': 'self', 'name': 'Test User', 'phone_number': '+14155550103',
             'relationship': None, 'is_self': True}])
        self.context.add_to_database(NS.MESSAGING, [
            {'message_id': 'm1', 'sender_person_id': 'a', 'sender_phone_number': '+14155550101',
             'recipient_person_id': 'self', 'recipient_phone_number': '+14155550103',
             'content': 'A short message about a meeting.', 'creation_timestamp': 1700000000.0},
            {'message_id': 'm2', 'sender_person_id': 'b', 'sender_phone_number': '+14155550102',
             'recipient_person_id': 'self', 'recipient_phone_number': '+14155550103',
             'content': 'Another meeting message.', 'creation_timestamp': 1700000100.0}])
        self.context.trace_tool = True
        self.adapter = SandboxReadAdapter()

    def oracle(self, name, args):
        oracle_context = copy.deepcopy(self.context)
        call = ChatCompletionMessageToolCall(id='call_audit', type='function',
                                             function=Function(name=name, arguments=json.dumps(args)))
        message = Message(sender=RoleType.AGENT, recipient=RoleType.EXECUTION_ENVIRONMENT,
                          content=openai_tool_call_to_python_code(call, {name}, name),
                          openai_tool_call_id=call.id, openai_function_name=name)
        console = code.InteractiveConsole({'search_contacts': search_contacts, 'search_messages': search_messages})
        with new_context(oracle_context):
            return respond_to_single_message(console, message, RoleType.EXECUTION_ENVIRONMENT)

    def test_exact_official_execution_result_all_filter_families(self):
        cases = [('search_contacts', {'person_id': 'a'}),
                 ('search_contacts', {'name': 'Alice'}),
                 ('search_contacts', {'phone_number': '+14155550102'}),
                 ('search_contacts', {'relationship': 'friend', 'is_self': False}),
                 ('search_contacts', {'is_self': True}),
                 ('search_contacts', {'person_id': 'absent'}),
                 ('search_messages', {'message_id': 'm2'}),
                 ('search_messages', {'content': 'meeting'}),
                 ('search_messages', {'sender_person_id': 'a'}),
                 ('search_messages', {'recipient_person_id': 'self'}),
                 ('search_messages', {'sender_phone_number': '+14155550101'}),
                 ('search_messages', {'recipient_phone_number': '+14155550103'}),
                 ('search_messages', {'creation_timestamp_lowerbound': 1700000000.0,
                                      'creation_timestamp_upperbound': 1700000000.0})]
        snapshot = self.adapter.capture(self.context)
        for name, args in cases:
            with self.subTest(name=name, args=args):
                expected = self.oracle(name, args)
                self.assertIsNone(expected.tool_call_exception)
                self.assertEqual(self.adapter.evaluate(snapshot, name, args).text, expected.content)

    def test_capture_and_query_do_not_mutate_source_or_trace(self):
        before = self.context.to_dict(serialize_console=False)
        global_before = get_current_context()
        snapshot = self.adapter.capture(self.context)
        result = self.adapter.evaluate(snapshot, 'search_contacts', {'is_self': False})
        self.assertEqual(self.context.to_dict(serialize_console=False), before)
        self.assertIs(get_current_context(), global_before)
        self.assertNotIn('HIDDEN_USER_CANARY', repr(snapshot))
        self.assertNotIn('HIDDEN_USER_CANARY', result.text)
        self.assertTrue(self.context.trace_tool)

    def test_capture_only_reads_two_source_relations(self):
        source = self.context
        class AllowedRelationsOnly:
            @property
            def max_sandbox_message_index(self):
                return source.max_sandbox_message_index
            def get_database(self, namespace):
                if namespace not in (NS.CONTACT, NS.MESSAGING):
                    raise AssertionError('Forbidden namespace read')
                return source.get_database(namespace)
            def to_dict(self, **kwargs):
                raise AssertionError('Full context copied')
        snapshot = self.adapter.capture(AllowedRelationsOnly())
        self.assertEqual(snapshot.row_counts, {str(NS.CONTACT): 3, str(NS.MESSAGING): 2})

    def test_historical_snapshot_survives_changed_current_relation(self):
        old = self.adapter.capture(self.context)
        old_result = self.adapter.evaluate(old, 'search_contacts', {'person_id': 'a'})
        current = self.context.get_database(NS.CONTACT)
        import polars as pl
        self.context.update_database(NS.CONTACT, current.with_columns(
            pl.when(pl.col('person_id') == 'a').then(pl.lit('Renamed Person')).otherwise(pl.col('name')).alias('name')))
        new = self.adapter.capture(self.context)
        self.assertNotEqual(old.source_hashes[str(NS.CONTACT)], new.source_hashes[str(NS.CONTACT)])
        self.assertEqual(old.source_hashes[str(NS.MESSAGING)], new.source_hashes[str(NS.MESSAGING)])
        self.assertEqual(old_result, self.adapter.evaluate(old, 'search_contacts', {'person_id': 'a'}))
        self.assertNotEqual(old_result.text, self.adapter.evaluate(new, 'search_contacts', {'person_id': 'a'}).text)

    def test_negative_query_becomes_positive_after_membership_change(self):
        args = {'person_id': 'new'}
        old = self.adapter.capture(self.context)
        self.assertEqual(self.adapter.evaluate(old, 'search_contacts', args).value, [])
        self.context.add_to_database(NS.CONTACT, [{'person_id': 'new', 'name': 'New Person',
            'phone_number': '+14155550104', 'relationship': None, 'is_self': False}])
        new = self.adapter.capture(self.context)
        self.assertEqual(len(self.adapter.evaluate(new, 'search_contacts', args).value), 1)
        self.assertEqual(self.adapter.evaluate(old, 'search_contacts', args).value, [])

    def test_query_errors_propagate_and_restore_context(self):
        snapshot = self.adapter.capture(self.context)
        global_before = get_current_context()
        for name, args, error in [('search_contacts', {}, ValueError),
                                  ('search_messages', {}, ValueError),
                                  ('search_contacts', {'not_a_parameter': 1}, TypeError),
                                  ('remove_contact', {'person_id': 'a'}, KeyError),
                                  ('search_contacts', {'phone_number': 'invalid'}, Exception)]:
            with self.subTest(name=name, args=args):
                with self.assertRaises(error):
                    self.adapter.evaluate(snapshot, name, args)
                self.assertIs(get_current_context(), global_before)
        self.assertEqual(self.adapter.counters['query_failures'], 5)

    def test_empty_relations_keep_official_schemas(self):
        empty = ExecutionContext()
        snapshot = self.adapter.capture(empty)
        self.assertEqual(self.adapter.evaluate(snapshot, 'search_contacts', {'is_self': False}).text, '[]')
        self.assertEqual(self.adapter.evaluate(snapshot, 'search_messages', {'message_id': 'absent'}).text, '[]')

    def test_snapshot_and_result_are_immutable_by_caller(self):
        snapshot = self.adapter.capture(self.context)
        with self.assertRaises(FrozenInstanceError):
            snapshot.checkpoint = 99
        snapshot.rows(NS.CONTACT)[0]['name'] = 'corrupted'
        result = self.adapter.evaluate(snapshot, 'search_contacts', {'person_id': 'a'})
        result.value[0]['name'] = 'corrupted'
        self.assertEqual(result.value[0]['name'], 'Alice Abbott')

    def test_public_call_extraction_uses_only_explicit_read_calls(self):
        messages = [{'role': 'user', 'content': 'Do not parse this as a query.'},
                    {'role': 'assistant', 'tool_calls': [
                        {'id': 'x', 'type': 'function', 'function': {'name': 'search_contacts', 'arguments': '{"is_self":false}'}},
                        {'id': 'y', 'type': 'function', 'function': {'name': 'remove_contact', 'arguments': '{"person_id":"a"}'}}]},
                    {'role': 'tool', 'name': 'search_contacts', 'content': 'HIDDEN_LABEL_CANARY'}]
        calls = observe_public_calls(messages)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments, {'is_self': False})
        self.assertEqual(calls[0].assistant_message_index, 1)
        self.assertNotIn('CANARY', repr(calls))
        with self.assertRaises(ValueError):
            observe_public_calls(messages + [messages[1]])

    def test_query_identity_ignores_argument_dictionary_order_only(self):
        self.assertEqual(query_key('search_contacts', {'name': 'Alice', 'is_self': False}),
                         query_key('search_contacts', {'is_self': False, 'name': 'Alice'}))
        self.assertNotEqual(query_key('search_contacts', {'name': 'Alice'}),
                            query_key('search_contacts', {'name': 'Alice', 'is_self': False}))

    def test_official_public_schemas_and_unchanged_message_limit(self):
        schemas = convert_to_openai_tools({'search_contacts': search_contacts, 'search_messages': search_messages})
        self.assertEqual({row['function']['name'] for row in schemas}, {'search_contacts', 'search_messages'})
        scenarios = named_multiple_user_turn_scenarios(ToolBackend.DEFAULT)
        self.assertEqual(len(scenarios), 28)
        self.assertEqual({scenario.max_messages for scenario in scenarios.values()}, {30})
        # Only data relations are supplied to the adapter, never Scenario/evaluation.
        for scenario in scenarios.values():
            snapshot = self.adapter.capture(scenario.starting_context)
            self.assertIsInstance(self.adapter.evaluate(snapshot, 'search_contacts', {'is_self': True}).value, list)


if __name__ == '__main__':
    unittest.main()
