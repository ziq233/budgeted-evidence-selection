"""No-network tests using official Concord response dataclasses."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

from agentip.config import Config
from experiments.concord_migration.transport import Budget, StrictProvider, canonical


TOOLS = [{"type": "function", "function": {
    "name": "read_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}}, "required": ["path"]}}}]
MESSAGES = [{"role": "user", "content": "Read the current file."}]


def response(*, content="current answer", call=None, finish=None, usage=None):
    message = {"role": "assistant", "content": content}
    if call is not None:
        message["tool_calls"] = [call]
    return {"model": "frozen-model", "choices": [{"message": message,
        "finish_reason": finish or ("tool_calls" if call else "stop")}],
        "usage": usage if usage is not None else {"prompt_tokens": 21,
            "completion_tokens": 3, "total_tokens": 24,
            "prompt_tokens_details": {"cached_tokens": 8}}}


def tool_call(arguments='{"path":"document.txt"}'):
    return {"id": "call-1", "type": "function", "function": {
        "name": "read_file", "arguments": arguments}}


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="concord-transport-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = Config(api_key="synthetic-secret-never-print", base_url="https://example.invalid/v1",
            model="frozen-model", enable_thinking=False, timeout_seconds=7,
            max_rounds=40, command_timeout_seconds=10, packages=[])
        self.protocol = {"model": self.config.model, "base_url": self.config.base_url,
            "budget_guard": 200000, "max_requests": 240,
            "max_requests_per_trial": 40, "max_response_tokens": 1200}
        self.budget = Budget(self.root, 200000, 240)
        self.provider = StrictProvider(self.config, self.protocol, self.root / "trial", self.budget)
        self.opener = Mock()
        self.provider.opener = self.opener

    def supply(self, body):
        raw = body if isinstance(body, bytes) else canonical(body)
        self.opener.open.return_value = io.BytesIO(raw)

    def ledger(self, name):
        return [json.loads(line) for line in
                (self.root / "trial" / name).read_text().splitlines()]

    def test_exact_payload_billing_and_official_return_classes(self):
        from qa_agent.llm import LLMResponse, TokenUsage
        self.supply(response())
        actual = self.provider.chat(MESSAGES, TOOLS)
        self.assertIsInstance(actual, LLMResponse)
        self.assertIsInstance(actual.usage, TokenUsage)
        self.assertEqual(actual.content, "current answer")
        self.assertEqual(self.provider.usage.total_tokens, 24)
        self.assertEqual((self.budget.used, self.budget.cached_tokens), (24, 8))
        self.assertEqual((self.budget.attempts, self.budget.responses), (1, 1))
        request = self.opener.open.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer " + self.config.api_key)
        self.assertEqual(self.opener.open.call_args.kwargs["timeout"], 7)
        payload = json.loads(request.data)
        self.assertEqual(payload, {"model": "frozen-model", "messages": MESSAGES,
            "tools": TOOLS, "temperature": 0, "enable_thinking": False,
            "parallel_tool_calls": False, "stream": False, "max_tokens": 1200})
        self.assertEqual(self.ledger("requests.jsonl")[0]["serialized_bytes"], len(request.data))
        self.assertEqual(self.ledger("responses.jsonl")[0]["response"], response())
        for file in self.root.rglob("*.json*"):
            self.assertNotIn(self.config.api_key, file.read_text())

    def test_tool_arguments_are_decoded_into_official_tool_call(self):
        from qa_agent.llm import ToolCall
        self.supply(response(content=None, call=tool_call()))
        actual = self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(actual.content, "")
        self.assertIsInstance(actual.tool_calls[0], ToolCall)
        self.assertEqual(actual.tool_calls[0].arguments, {"path": "document.txt"})

    def test_http_failure_redacts_key_and_latches_shared_budget(self):
        self.opener.open.side_effect = HTTPError("https://example.invalid/v1", 429,
            "quota", {}, io.BytesIO(self.config.api_key.encode()))
        with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.opener.open.call_count, 1)
        self.assertEqual(self.ledger("api_errors.jsonl")[0]["body"], "[REDACTED]")
        other = StrictProvider(self.config, self.protocol, self.root / "trial2", self.budget)
        other.opener = Mock()
        with self.assertRaisesRegex(RuntimeError, "earlier error"):
            other.chat(MESSAGES, TOOLS)
        other.opener.open.assert_not_called()
        self.assertEqual((self.budget.attempts, self.budget.responses), (1, 0))

    def test_network_error_does_not_retry_or_expose_exception_secret(self):
        self.opener.open.side_effect = URLError(self.config.api_key)
        with self.assertRaises(RuntimeError) as caught:
            self.provider.chat(MESSAGES, TOOLS)
        self.assertNotIn(self.config.api_key, str(caught.exception))
        self.assertEqual(self.opener.open.call_count, 1)
        self.assertTrue(self.budget.failed)
        self.assertNotIn(self.config.api_key,
                         (self.root / "trial" / "api_errors.jsonl").read_text())

    def test_raw_invalid_json_is_saved_and_stops_batch(self):
        self.supply(b"not-json")
        with self.assertRaisesRegex(RuntimeError, "Invalid response JSON"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.ledger("responses.jsonl")[0]["raw_response"], "not-json")
        self.assertEqual((self.budget.responses, self.budget.used), (1, 0))
        self.assertTrue(self.budget.failed)

    def test_invalid_utf8_is_not_silently_repaired(self):
        self.supply(b'"\xff"')
        with self.assertRaisesRegex(RuntimeError, "Invalid response JSON"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(len(self.ledger("responses.jsonl")), 1)

    def test_truncated_response_is_billed_before_rejection(self):
        self.supply(response(finish="length"))
        with self.assertRaisesRegex(RuntimeError, "finish_reason"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.budget.used, 24)
        self.assertTrue(self.budget.failed)
        with self.assertRaises(RuntimeError):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.opener.open.call_count, 1)

    def test_missing_usage_stops_without_fabricating_zero_usage(self):
        body = response()
        del body["usage"]
        self.supply(body)
        with self.assertRaisesRegex(RuntimeError, "provider usage"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertTrue(self.budget.failed)
        self.assertFalse(json.loads((self.root / "usage.json").read_text())["accounting_complete"])

    def test_missing_cache_is_an_explicit_error(self):
        body = response()
        del body["usage"]["prompt_tokens_details"]
        self.supply(body)
        with self.assertRaisesRegex(RuntimeError, "cached_tokens"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertTrue(self.budget.failed)

    def test_cache_cannot_exceed_prompt(self):
        body = response()
        body["usage"]["prompt_tokens_details"]["cached_tokens"] = 22
        self.supply(body)
        with self.assertRaisesRegex(RuntimeError, "cached_tokens"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_boolean_is_not_valid_token_count(self):
        body = response()
        body["usage"]["completion_tokens"] = True
        self.supply(body)
        with self.assertRaisesRegex(RuntimeError, "token accounting"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_inconsistent_usage_is_rejected(self):
        body = response()
        body["usage"]["total_tokens"] = 25
        self.supply(body)
        with self.assertRaisesRegex(RuntimeError, "reconcile"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_invalid_tool_json_is_billed_and_not_replaced_with_empty_object(self):
        self.supply(response(content=None, call=tool_call("{")))
        with self.assertRaises(RuntimeError):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.budget.used, 24)
        self.assertTrue(self.budget.failed)

    def test_tool_argument_array_is_not_replaced_with_empty_object(self):
        self.supply(response(content=None, call=tool_call("[]")))
        with self.assertRaisesRegex(RuntimeError, "decode to an object"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_duplicate_json_keys_are_rejected(self):
        self.supply(response(content=None, call=tool_call('{"path":"a","path":"b"}')))
        with self.assertRaisesRegex(RuntimeError, "Duplicate JSON"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_nonfinite_arguments_are_rejected(self):
        self.supply(response(content=None, call=tool_call('{"path":NaN}')))
        with self.assertRaisesRegex(RuntimeError, "Non-finite JSON"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_unknown_tool_is_rejected(self):
        call = tool_call()
        call["function"]["name"] = "shell"
        self.supply(response(content=None, call=call))
        with self.assertRaisesRegex(RuntimeError, "Unknown tool"):
            self.provider.chat(MESSAGES, TOOLS)

    def test_request_budget_is_checked_before_sending(self):
        self.budget.attempts = self.budget.max_requests
        with self.assertRaisesRegex(RuntimeError, "Request limit"):
            self.provider.chat(MESSAGES, TOOLS)
        self.opener.open.assert_not_called()

    def test_trial_request_budget_is_checked_before_sending(self):
        self.provider.attempts = 40
        with self.assertRaisesRegex(RuntimeError, "Request limit"):
            self.provider.chat(MESSAGES, TOOLS)
        self.opener.open.assert_not_called()

    def test_token_guard_includes_serialized_request_and_allowance(self):
        self.budget.used = self.budget.max_tokens - 4096
        with self.assertRaisesRegex(RuntimeError, "Token budget guard"):
            self.provider.chat(MESSAGES, TOOLS)
        self.opener.open.assert_not_called()

    def test_unexpected_provider_budget_overrun_is_billed_then_stops(self):
        self.supply(response(usage={"prompt_tokens": 200000, "completion_tokens": 1,
            "total_tokens": 200001, "prompt_tokens_details": {"cached_tokens": 0}}))
        with self.assertRaisesRegex(RuntimeError, "exceeded the frozen token budget"):
            self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(self.budget.used, 200001)
        self.assertTrue(self.budget.failed)

    def test_integrity_callback_runs_before_request_and_can_stop_it(self):
        callback = Mock(side_effect=ValueError("fixture changed"))
        self.provider.before_request = callback
        with self.assertRaisesRegex(RuntimeError, "fixture changed"):
            self.provider.chat(MESSAGES, TOOLS)
        callback.assert_called_once_with()
        self.opener.open.assert_not_called()
        self.assertEqual(self.budget.attempts, 0)

    def test_model_cannot_change_after_freeze(self):
        self.provider.model = "different-model"
        with self.assertRaisesRegex(RuntimeError, "Model changed"):
            self.provider.chat(MESSAGES, TOOLS)
        self.opener.open.assert_not_called()

    def test_model_protocol_mismatch_rejected_at_construction(self):
        changed = dict(self.protocol, model="different-model")
        with self.assertRaisesRegex(ValueError, "model"):
            StrictProvider(self.config, changed, self.root / "trial2", self.budget)

    def test_response_credentials_are_redacted_in_all_ledger_copies(self):
        self.supply(response(content="answer " + self.config.api_key))
        result = self.provider.chat(MESSAGES, TOOLS)
        self.assertEqual(result.content, "answer [REDACTED]")
        for file in self.root.rglob("*.json*"):
            self.assertNotIn(self.config.api_key, file.read_text())

    def test_credential_in_request_content_is_rejected_before_network(self):
        with self.assertRaisesRegex(RuntimeError, "Credential appeared"):
            self.provider.chat([{"role": "user", "content": self.config.api_key}], TOOLS)
        self.opener.open.assert_not_called()

    def test_budget_ledger_cannot_be_reset(self):
        with self.assertRaises(FileExistsError):
            Budget(self.root, 200000, 240)

    def test_trial_ledger_cannot_be_reused(self):
        self.supply(response())
        self.provider.chat(MESSAGES, TOOLS)
        with self.assertRaises(FileExistsError):
            StrictProvider(self.config, self.protocol, self.root / "trial", self.budget)


if __name__ == "__main__":
    unittest.main()
