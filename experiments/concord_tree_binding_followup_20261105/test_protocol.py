"""Offline action-contract and stop-latch checks; never call a real API."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agentip.config import Config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_binding_20261105.benchmark import SCHEMA
from experiments.concord_tree_binding_20261105.wire import parse, validate
from . import protocol_probe as probe


def response(content):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24,
                      "prompt_tokens_details": {"cached_tokens": 0}}}


def read_action():
    return {"action": "read_source", "path": probe.SOURCE_PATH, "items": [], "value": None}


def answer_action():
    return {"action": "answer", "path": None,
            "items": [{"item": i, "source": probe.SOURCE_PATH, "observed_load": load,
                       "threshold": 10, "high_band": load >= 10,
                       "selected_value": 3 if load < 10 else 7}
                      for i, load in enumerate((9, 10, 11), 1)],
            "value": "total_allocation=17"}


def fake_config():
    return Config("fake-protocol-test-secret", "https://example.invalid/v1", "test", False, 3, 4, 1, [])


class ProtocolContracts(unittest.TestCase):
    def setUp(self):
        self.sources = {probe.SOURCE_PATH: probe.SOURCE_TEXT}

    def test_valid_read_and_answer(self):
        probe.accept_read(read_action(), self.sources)
        self.assertTrue(probe.accept_answer(answer_action(), self.sources, probe.fixture())["all_fields_correct"])

    def test_conditional_schema_requires_explicit_decode_locally(self):
        bad_read = read_action()
        bad_read["items"] = [answer_action()["items"][0]]
        bad_answer = answer_action()
        bad_answer["items"] = []
        for value in (bad_read, bad_answer):
            # This is a documented limitation of the reused basic validator.
            validate(value, SCHEMA)
            with self.assertRaises(ValueError):
                probe.validate_action(value, self.sources)

    def test_read_rejects_value_and_unknown_path(self):
        for field, value in (("value", "total_allocation=17"), ("path", "corpus/unknown.txt"), ("path", None)):
            action = read_action()
            action[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                probe.validate_action(action, self.sources)

    def test_answer_rejects_path_and_wrong_number_of_items(self):
        variants = []
        action = answer_action()
        action["path"] = probe.SOURCE_PATH
        variants.append(action)
        for count in (0, 1, 2, 4):
            action = answer_action()
            action["items"] = [copy.deepcopy(action["items"][0]) for _ in range(count)]
            variants.append(action)
        for action in variants:
            with self.subTest(action=action), self.assertRaises(ValueError):
                probe.validate_action(action, self.sources)

    def test_schema_rejects_extra_missing_wrong_types(self):
        variants = []
        action = read_action()
        action["extra"] = "value"
        variants.append(action)
        action = read_action()
        del action["value"]
        variants.append(action)
        action = read_action()
        action["items"] = "[]"
        variants.append(action)
        action = answer_action()
        action["items"][0]["threshold"] = True
        variants.append(action)
        for action in variants:
            with self.subTest(action=action), self.assertRaises(ValueError):
                probe.validate_action(action, self.sources)

    def test_parse_refuses_text_fences_and_duplicate_keys(self):
        for text in ("Read corpus/protocol_probe.txt", "```json\n{}\n```", '{"action":"read_source","action":"answer"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(response(text), SCHEMA)

    def test_stage_and_numeric_failures_are_errors(self):
        with self.assertRaises(ValueError):
            probe.accept_read(answer_action(), self.sources)
        with self.assertRaises(ValueError):
            probe.accept_answer(read_action(), self.sources, probe.fixture())
        for field, value in (("selected_value", 999), ("source", "corpus/wrong.txt"), ("high_band", True)):
            action = answer_action()
            action["items"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.accept_answer(action, self.sources, probe.fixture())

    def test_full_mocked_probe_two_calls_accounted_no_credentials(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "probe"
            cfg = fake_config()
            probe.prepare(output, cfg)
            opener = Mock()
            opener.open.side_effect = [io.BytesIO(canonical(response(canonical(value).decode())))
                                       for value in (read_action(), answer_action())]
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener):
                summary = probe.run(output, cfg)
            self.assertTrue(summary["gate_passed"])
            self.assertEqual(summary["total_tokens"], 48)
            self.assertEqual(opener.open.call_count, 2)
            self.assertEqual(probe.read(output / "usage.json")["attempted_requests"], 2)
            for path in output.rglob("*.json*"):
                self.assertNotIn(cfg.api_key, path.read_text())
            with self.assertRaises(FileExistsError):
                probe.run(output, cfg)
            with self.assertRaises(FileExistsError):
                probe.prepare(output, cfg)

    def test_plain_text_stops_after_one_call_and_preserves_usage(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "probe"
            cfg = fake_config()
            probe.prepare(output, cfg)
            opener = Mock()
            opener.open.return_value = io.BytesIO(canonical(response("ordinary tool text")))
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener):
                with self.assertRaises(RuntimeError):
                    probe.run(output, cfg)
                with self.assertRaises(FileExistsError):
                    probe.run(output, cfg)
            self.assertEqual(opener.open.call_count, 1)
            usage = probe.read(output / "usage.json")
            self.assertEqual(usage["reported_total_tokens"], 24)
            self.assertTrue(usage["failed"])
            self.assertEqual(probe.read(output / "failure.json")["stage"], "read_source")
            self.assertFalse((output / "call-2").exists())

    def test_frozen_input_change_stops_before_network(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "probe"
            cfg = fake_config()
            probe.prepare(output, cfg)
            (output / "prepared.json").write_text("{}")
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener") as network:
                with self.assertRaisesRegex(RuntimeError, "Frozen probe inputs changed"):
                    probe.run(output, cfg)
            network.assert_not_called()
            self.assertEqual(probe.read(output / "usage.json")["attempted_requests"], 0)


if __name__ == "__main__":
    unittest.main()
