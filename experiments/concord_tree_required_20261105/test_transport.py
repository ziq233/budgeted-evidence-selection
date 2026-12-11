"""Mocked wire-contract tests; no model or network calls."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'reproductions/concord-migration-contract-20261013/upstream/bench'))
from agentip.config import Config
from .transport import Budget, RequiredProvider, canonical, TOOL_CHOICE


TOOLS = [{'type': 'function', 'function': {
    'name': 'next_action', 'parameters': {'type': 'object',
        'properties': {'action': {'type': 'string', 'enum': ['read_source', 'answer']},
                       'path': {'type': ['string', 'null']},
                       'value': {'type': ['string', 'null']}},
        'required': ['action', 'path', 'value'], 'additionalProperties': False}}}]
MESSAGES = [{'role': 'user', 'content': 'Return the stated value with next_action.'}]


def tool_call(identity='call-1', arguments='{"action":"answer","path":null,"value":"42"}'):
    return {'id': identity, 'type': 'function', 'function': {
        'name': 'next_action', 'arguments': arguments}}


def response(calls=None, content=None, finish=None):
    message = {'role': 'assistant', 'content': content}
    if calls is not None:
        message['tool_calls'] = calls
    return {'choices': [{'message': message,
        'finish_reason': finish or ('tool_calls' if calls else 'stop')}],
        'usage': {'prompt_tokens': 21, 'completion_tokens': 3, 'total_tokens': 24,
                  'prompt_tokens_details': {'cached_tokens': 8}}}


class RequiredTransportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='required-tools-test-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = Config(api_key='synthetic-secret-not-real',
            base_url='https://example.invalid/v1', model='frozen-model',
            enable_thinking=False, timeout_seconds=7, max_rounds=40,
            command_timeout_seconds=10, packages=[])
        self.protocol = {'model': self.config.model, 'base_url': self.config.base_url,
            'budget_guard': 100000, 'max_requests': 20,
            'max_requests_per_trial': 40, 'max_response_tokens': 1200,
            'tool_choice': TOOL_CHOICE}
        self.budget = Budget(self.root, 100000, 20)
        self.provider = RequiredProvider(self.config, self.protocol,
            self.root/'trial', self.budget)
        self.provider.opener = Mock()

    def supply(self, body):
        self.provider.opener.open.return_value = io.BytesIO(canonical(body))

    def ledger(self, name):
        return [json.loads(s) for s in (self.root/'trial'/name).read_text().splitlines()]

    def assert_billed_and_stopped(self):
        self.assertEqual(self.budget.used, 24)
        self.assertEqual(self.budget.responses, 1)
        self.assertTrue(self.budget.failed)
        self.assertEqual(len(self.ledger('responses.jsonl')), 1)
        with self.assertRaisesRegex(RuntimeError, 'earlier error'):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.provider.opener.open.call_count, 1)

    def test_wire_payload_and_ledger_both_require_single_tool(self):
        body = response([tool_call()])
        self.supply(body)
        actual = self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(actual.tool_calls[0].name, 'next_action')
        self.assertEqual(actual.tool_calls[0].arguments,
                         {'action': 'answer', 'path': None, 'value': '42'})
        wire = self.provider.opener.open.call_args.args[0]
        expected = {'model': 'frozen-model', 'messages': MESSAGES, 'tools': TOOLS,
            'temperature': 0, 'enable_thinking': False, 'parallel_tool_calls': False,
            'tool_choice': TOOL_CHOICE, 'stream': False, 'max_tokens': 1200}
        self.assertEqual(json.loads(wire.data), expected)
        entry = self.ledger('requests.jsonl')[0]
        self.assertEqual(entry['payload'], expected)
        self.assertEqual(entry['payload_sha256'], hashlib.sha256(wire.data).hexdigest())
        self.assertEqual(entry['serialized_bytes'], len(wire.data))
        self.assertEqual((self.budget.used, self.budget.cached_tokens), (24, 8))
        self.assertEqual(wire.get_header('Authorization'), 'Bearer '+self.config.api_key)
        for path in self.root.rglob('*.json*'):
            self.assertNotIn(self.config.api_key, path.read_text())

    def test_ordinary_text_answer_is_billed_then_rejected_without_extraction(self):
        self.supply(response(content='The answer is 42.'))
        with self.assertRaisesRegex(RuntimeError, 'exactly one structured next_action call'):
            self.provider.chat(MESSAGES, TOOLS)
        self.assert_billed_and_stopped()

    def test_explicit_empty_calls_are_billed_then_rejected(self):
        self.supply(response([], content='42'))
        with self.assertRaisesRegex(RuntimeError, 'exactly one structured next_action call'):
            self.provider.chat(MESSAGES, TOOLS)
        self.assert_billed_and_stopped()

    def test_multiple_calls_are_billed_then_rejected(self):
        self.supply(response([tool_call(), tool_call('call-2')]))
        with self.assertRaisesRegex(RuntimeError, 'exactly one structured next_action call'):
            self.provider.chat(MESSAGES, TOOLS)
        self.assert_billed_and_stopped()

    def test_tool_markup_in_text_is_not_parsed_as_a_call(self):
        self.supply(response(content='<tool_call>{"name":"answer"}</tool_call>'))
        with self.assertRaisesRegex(RuntimeError, 'ordinary assistant content'):
            self.provider.chat(MESSAGES, TOOLS)
        self.assert_billed_and_stopped()

    def test_malformed_tool_arguments_are_billed_then_rejected(self):
        self.supply(response([tool_call(arguments='{')]))
        with self.assertRaises(RuntimeError):
            self.provider.chat(MESSAGES, TOOLS)
        self.assert_billed_and_stopped()

    def test_required_protocol_cannot_be_omitted_or_weakened(self):
        for choice in (None, 'required', 'auto', 'none', {'type': 'function'}, {'type':'function','function':{'name':'answer'}}):
            with self.subTest(choice=choice):
                protocol = {**self.protocol, 'tool_choice': choice}
                with self.assertRaisesRegex(ValueError, 'force the named'):
                    RequiredProvider(self.config, protocol, self.root/'other', self.budget)
        self.provider.opener.open.assert_not_called()

    def test_protocol_mutation_and_empty_tools_stop_before_wire(self):
        self.provider.protocol['tool_choice'] = 'auto'
        with self.assertRaisesRegex(RuntimeError, 'remain the named'):
            self.provider.chat(MESSAGES, TOOLS)
        self.provider.opener.open.assert_not_called()
        self.assertEqual(self.budget.attempts, 0)

    def test_empty_tools_stop_before_wire(self):
        with self.assertRaisesRegex(RuntimeError, 'nonempty tools'):
            self.provider.chat(MESSAGES, [])
        self.provider.opener.open.assert_not_called()
        self.assertEqual(self.budget.attempts, 0)

    def test_wrong_named_schema_stops_before_wire(self):
        tools = [{'type': 'function', 'function': {'name': 'answer'}}]
        with self.assertRaisesRegex(RuntimeError, 'exactly the next_action schema'):
            self.provider.chat(MESSAGES, tools)
        self.provider.opener.open.assert_not_called()
        self.assertEqual(self.budget.attempts, 0)

    def test_unsupported_api_parameter_does_not_retry_or_remove_constraint(self):
        self.provider.opener.open.side_effect = HTTPError(
            'https://example.invalid/v1', 400, 'bad request', {},
            io.BytesIO(('unsupported tool_choice '+self.config.api_key).encode()))
        with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertTrue(self.budget.failed)
        self.assertEqual(self.provider.opener.open.call_count, 1)
        self.assertEqual(self.ledger('requests.jsonl')[0]['payload']['tool_choice'], TOOL_CHOICE)
        self.assertNotIn(self.config.api_key,
            (self.root/'trial'/'api_errors.jsonl').read_text())


if __name__ == '__main__':
    unittest.main()
