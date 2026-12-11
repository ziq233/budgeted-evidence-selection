"""Actual no-model executor checks, including its permutation selection rules."""
import code
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import polars as pl

from .execution import AuditedExecutionEnvironment
from .projection import TemporalProjection
from .sandbox import SandboxReadAdapter, search_contacts, search_messages
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from tool_sandbox.common.execution_context import (
    DatabaseNamespace as NS, ExecutionContext, RoleType, get_current_context, new_context,
)
from tool_sandbox.common.message_conversion import Message, openai_tool_call_to_python_code
from tool_sandbox.roles import execution_environment as official
from tool_sandbox.tools.contact import modify_contact, remove_contact


class RecordingProjection:
    def __init__(self, adapter=None):
        self.adapter = adapter or SandboxReadAdapter()
        self.events = []

    def record(self, call_id, name, args, text, snapshot):
        self.events.append((call_id, name, args, text, snapshot))


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        self.context = ExecutionContext()
        self.context.trace_tool = True
        self.context.add_to_database(NS.SANDBOX, [
            {'sender': RoleType.USER, 'recipient': RoleType.AGENT, 'content': 'Public request.'}])
        self.context.update_database(NS.CONTACT, pl.DataFrame([
            {'person_id': 'a', 'name': 'Before', 'phone_number': '+14155550101',
             'relationship': 'friend', 'is_self': False}], schema={
                 k: v for k, v in ExecutionContext.dbs_schemas[NS.CONTACT].items()
                 if k != 'sandbox_message_index'}))
        self.context.interactive_console = code.InteractiveConsole({
            'search_contacts': search_contacts, 'search_messages': search_messages,
            'modify_contact': modify_contact, 'remove_contact': remove_contact})
        self.registry = {}
        self.original_single = official.respond_to_single_message
        self.original_group = official.respond_to_messages

    def tearDown(self):
        self.assertIs(official.respond_to_single_message, self.original_single)
        self.assertIs(official.respond_to_messages, self.original_group)

    def call(self, call_id, name, arguments):
        self.registry[call_id] = (name, arguments)
        call = ChatCompletionMessageToolCall(id=call_id, type='function',
                function=Function(name=name, arguments=json.dumps(arguments)))
        return Message(sender=RoleType.AGENT, recipient=RoleType.EXECUTION_ENVIRONMENT,
            content=openai_tool_call_to_python_code(call, {name}, name),
            openai_tool_call_id=call_id, openai_function_name=name)

    def execute(self, messages, projector=None):
        projector = projector or RecordingProjection()
        environment = AuditedExecutionEnvironment(projector, self.registry)
        with new_context(self.context):
            environment.add_messages(messages)
            environment.respond()
            final_context = get_current_context()
            responses = [m for m in environment.get_messages()
                         if m.sender == RoleType.EXECUTION_ENVIRONMENT]
        return environment, projector, final_context, responses

    def test_read_before_write_uses_selected_original_snapshot(self):
        with TemporaryDirectory() as directory:
            projector = TemporalProjection(Path(directory)/'projection', 'temporal_dual')
            env, projector, final, responses = self.execute([
                self.call('read_a', 'search_contacts', {'person_id': 'a'}),
                self.call('write_a', 'modify_contact', {'person_id': 'a', 'name': 'After'})], projector)
            self.assertEqual(env.audit[0]['selected_group'], 0)
            self.assertEqual(env.audit[0]['groups_executed'], 2)
            self.assertEqual(env.counters['recorded_read_events'], 1)
            self.assertEqual(env.counters['discarded_successful_read_executions'], 1)
            self.assertIn("'name': 'Before'", projector.events['read_a'].observed_text)
            self.assertEqual(final.get_database(NS.CONTACT)['name'].to_list(), ['After'])
            self.assertIn("'name': 'Before'", responses[0].content)
            old = next(iter(projector.temporal.events.values()))
            self.assertIn("'name': 'Before'", old.content)

    def test_failing_later_permutation_selects_its_read_and_context(self):
        env, projector, final, responses = self.execute([
            self.call('modify_a', 'modify_contact', {'person_id': 'a', 'name': 'After'}),
            self.call('read_a', 'search_contacts', {'person_id': 'a'}),
            self.call('remove_a', 'remove_contact', {'person_id': 'a'})])
        self.assertEqual(env.audit[0]['groups_executed'], 4)
        self.assertEqual(env.audit[0]['selected_group'], 3)
        self.assertTrue(env.audit[0]['selected_group_failed'])
        self.assertEqual([r.openai_tool_call_id for r in responses], ['read_a', 'remove_a', 'modify_a'])
        self.assertIsNotNone(responses[-1].tool_call_exception)
        self.assertEqual(len(projector.events), 1)
        self.assertIn("'name': 'Before'", projector.events[0][3])
        self.assertTrue(final.get_database(NS.CONTACT).is_empty())

    def test_failed_read_preserves_official_error_and_does_not_record(self):
        env, projector, final, responses = self.execute([self.call('bad', 'search_contacts', {})])
        self.assertEqual(projector.events, [])
        self.assertIsNotNone(responses[0].tool_call_exception)
        self.assertIn('ValueError', responses[0].content)
        self.assertEqual(env.counters['official_read_errors'], 1)
        self.assertEqual(projector.adapter.counters['query_attempts'], 0)

    def test_two_independent_reads_record_only_chosen_group(self):
        env, projector, _, responses = self.execute([
            self.call('a', 'search_contacts', {'person_id': 'a'}),
            self.call('b', 'search_messages', {'message_id': 'absent'})])
        self.assertEqual([x[0] for x in projector.events], ['a', 'b'])
        self.assertEqual([x.openai_tool_call_id for x in responses], ['a', 'b'])
        self.assertEqual(env.counters['verified_read_executions'], 4)
        self.assertEqual(env.counters['recorded_read_events'], 2)

    def test_unsupported_write_is_unmodified_and_uncaptured(self):
        env, projector, final, _ = self.execute([
            self.call('write', 'modify_contact', {'person_id': 'a', 'name': 'After'})])
        self.assertEqual(projector.events, [])
        self.assertEqual(projector.adapter.counters['snapshots'], 0)
        self.assertEqual(final.get_database(NS.CONTACT)['name'].to_list(), ['After'])

    def test_system_import_does_not_require_registry_or_emit_event(self):
        message = Message(sender=RoleType.SYSTEM, recipient=RoleType.EXECUTION_ENVIRONMENT,
                          content='import math\ncustom_system_value = math.sqrt(9)')
        _, projector, final, responses = self.execute([message])
        self.assertEqual(projector.events, [])
        self.assertEqual(responses, [])
        self.assertEqual(final.interactive_console.locals['custom_system_value'], 3)

    def test_capture_failure_restores_hooks_and_does_not_execute_tool(self):
        class FailingAdapter(SandboxReadAdapter):
            def capture(self, context):
                raise RuntimeError('explicit capture failure')
        projector = RecordingProjection(FailingAdapter())
        with self.assertRaisesRegex(RuntimeError, 'explicit capture failure'):
            self.execute([self.call('read', 'search_contacts', {'person_id': 'a'})], projector)
        self.assertEqual(projector.events, [])
        self.assertNotIn('read_response', self.context.interactive_console.locals)

    def test_registry_mismatch_raises_instead_of_recording_wrong_source(self):
        message = self.call('read', 'search_contacts', {'person_id': 'a'})
        self.registry['read'] = ('search_contacts', {'person_id': 'missing'})
        projector = RecordingProjection()
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.execute([message], projector)
        self.assertEqual(projector.events, [])

    def test_wrong_registered_tool_name_rejected_even_when_outputs_would_match(self):
        for registered_name, registered_args in (
                ('search_messages', {'message_id': 'missing'}),
                ('remove_contact', {'person_id': 'missing'})):
            with self.subTest(registered_name=registered_name):
                message = self.call('read', 'search_contacts', {'person_id': 'missing'})
                self.registry['read'] = (registered_name, registered_args)
                projector = RecordingProjection()
                with self.assertRaisesRegex(ValueError, 'registration name'):
                    self.execute([message], projector)
                self.assertEqual(projector.events, [])
                self.assertEqual(projector.adapter.counters['snapshots'], 0)
                self.assertNotIn('read_response', self.context.interactive_console.locals)

    def test_record_failure_also_restores_hooks(self):
        class FailingProjection(RecordingProjection):
            def record(self, *args):
                raise RuntimeError('explicit record failure')
        with self.assertRaisesRegex(RuntimeError, 'explicit record failure'):
            self.execute([self.call('read', 'search_contacts', {'person_id': 'a'})], FailingProjection())

    def test_missing_supported_registry_entry_fails_closed(self):
        message = self.call('read', 'search_contacts', {'person_id': 'a'})
        self.registry.clear()
        with self.assertRaisesRegex(ValueError, 'registration'):
            self.execute([message])


if __name__ == '__main__':
    unittest.main()
