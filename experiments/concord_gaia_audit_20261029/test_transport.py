import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import URLError

from are.simulation.exceptions import FatalError
from agentip.config import Config
from experiments.concord_gaia_audit_20261029.transport import Ledger, LedgerEngine


class FakeReply:
    def __init__(self, value):
        self.data = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return self.data


class Opener:
    def __init__(self, value=None, error=None):
        self.value, self.error, self.calls = value, error, 0

    def open(self, request, timeout):
        self.calls += 1
        if self.error:
            raise self.error
        return FakeReply(self.value)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = Config("test-noncredential-abcdef", "https://example.invalid/v1",
                             "test-model", False, 10, 10, 10, [])
        self.ledger = Ledger(self.temp.name, self.config)
        self.engine = LedgerEngine(self.config, self.ledger, "agent")
        self.body = {
            "choices": [{"finish_reason": "stop", "message": {
                "content": 'Thought: test\nAction: {"value": True}<end_action>tail'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
                      "prompt_tokens_details": {"cached_tokens": 3}},
        }

    def test_native_conversion_usage_and_stop(self):
        self.engine.opener = Opener(self.body)
        output, metadata = self.engine.chat_completion(
            [{"role": "tool-response", "content": "observed public value"}],
            ["<end_action>"],
        )
        self.assertEqual(output, 'Thought: test\nAction: {"value": true}')
        self.assertEqual(metadata["total_tokens"], 14)
        self.assertGreaterEqual(metadata["completion_duration"], 0)
        request = json.loads((Path(self.temp.name) / "requests.jsonl").read_text())
        self.assertEqual(request["payload"]["messages"][0]["role"], "user")
        self.assertNotIn("stop", request["payload"])
        self.assertEqual(self.ledger.totals["agent"]["cached_tokens"], 3)

    def test_failed_transport_latches_and_never_retries(self):
        self.engine.opener = Opener(error=URLError("test unavailable"))
        for _ in range(2):
            with self.assertRaises(FatalError):
                self.engine.chat_completion([{"role": "user", "content": "hello"}])
        self.assertEqual(self.engine.opener.calls, 1)
        self.assertEqual(self.ledger.attempts, 1)
        self.assertEqual(self.ledger.accounted, 0)

    def test_invalid_usage_keeps_actual_response_and_errors(self):
        self.body["usage"]["total_tokens"] = 13
        self.engine.opener = Opener(self.body)
        with self.assertRaises(FatalError):
            self.engine.simple_call("hello")
        self.assertEqual(self.ledger.responses, 1)
        self.assertEqual(self.ledger.accounted, 0)
        self.assertTrue((Path(self.temp.name) / "responses.jsonl").is_file())

    def test_judge_is_accounted_separately_in_same_total(self):
        self.engine.opener = Opener(self.body)
        self.engine.simple_call("agent public prompt")
        judge = LedgerEngine(self.config, self.ledger, "online_judge")
        judge.opener = Opener(self.body)
        judge.simple_call("judge private scoring prompt")
        usage = json.loads((Path(self.temp.name) / "usage.json").read_text())
        self.assertEqual(usage["total_tokens"], 28)
        self.assertEqual(len(usage["roles"]), 2)
        requests = (Path(self.temp.name) / "requests.jsonl").read_text().splitlines()
        self.assertNotIn("judge private", requests[0])


if __name__ == "__main__":
    unittest.main()
