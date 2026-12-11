"""Offline pilot preparation and stop/accounting checks; all HTTP is mocked."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agentip.config import Config
from experiments.concord_migration.transport import canonical
from . import live_pilot as pilot


def config():
    gate = pilot.read(pilot.PROBE / "protocol.json")
    return Config("fake-live-pilot-test-secret", gate["base_url"], gate["model"], False, 3, 4, 1, [])


def answer(case):
    return {"action": "answer", "path": None,
            "items": [{"item": i, "source": c["source"], "observed_load": c["observed_load"],
                       "threshold": c["public_threshold"], "high_band": c["observed_load"] >= c["public_threshold"],
                       "selected_value": c["selected_value"]}
                      for i, c in enumerate(case["evaluator"]["conditions"], 1)],
            "value": case["evaluator"]["answer"]}


def response(value):
    return io.BytesIO(canonical({"choices": [{"finish_reason": "stop",
                        "message": {"role": "assistant", "content": value if isinstance(value, str) else canonical(value).decode()}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24,
                                  "prompt_tokens_details": {"cached_tokens": 2}}}))


class PilotContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = pilot.select_cases(pilot.read(pilot.PREVIOUS / "prepared.json"))

    def test_complete_factorial_selection_does_not_read_outcomes(self):
        changed = copy.deepcopy(self.cases)
        for case in changed:
            case["modes"] = {}
            case["case"]["evaluator"] = {"answer": "irrelevant sentinel"}
        self.assertEqual([c["id"] for c in pilot.select_cases(changed)], [c["id"] for c in self.cases])
        with self.assertRaises(ValueError):
            pilot.select_cases(changed[:-1])
        with self.assertRaises(ValueError):
            pilot.select_cases(changed + [changed[0]])

    def test_schema_compatibility_and_rendering_are_separate(self):
        for case in self.cases:
            pilot.check_compatibility(case)
            changed = copy.deepcopy(case)
            changed["case"]["evaluator"] = {"answer": "DO_NOT_SEND_EVALUATION_LABELS"}
            for mode in pilot.MODES:
                self.assertEqual(pilot.render_arm(case, mode), pilot.render_arm(changed, mode))
                self.assertNotIn("DO_NOT_SEND_EVALUATION_LABELS", canonical(pilot.render_arm(changed, mode)).decode())

    def test_unknown_position_and_cross_source_schema_are_rejected(self):
        changed = copy.deepcopy(self.cases[0])
        changed["modes"]["stock"]["statistics"]["kept_positions"].append([99999, 0])
        with self.assertRaises(ValueError):
            pilot.render_arm(changed, "stock")
        changed = copy.deepcopy(self.cases[0])
        changed["case"]["evaluator"]["conditions"][0]["value_source"] = "corpus/other.txt"
        with self.assertRaises(ValueError):
            pilot.check_compatibility(changed)

    def test_full_fixed_plan_mocked_once_and_paired_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pilot"
            cfg = config()
            prepared_result = pilot.prepare(output, cfg)
            self.assertEqual(prepared_result["trials"], 60)
            protocol = pilot.read(output / "protocol.json")
            cases = {case["id"]: case for case in pilot.read(output / "prepared.json")}
            mocked_responses = []
            for index, trial in enumerate(protocol["trials"]):
                case = cases[trial["case"]]
                if index == 0:
                    source = next(iter(case["sources"]))
                    mocked_responses.append(response({"action": "read_source", "path": source, "items": [], "value": None}))
                mocked_responses.append(response(answer(case)))
            opener = Mock()
            opener.open.side_effect = mocked_responses
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener), contextlib.redirect_stdout(io.StringIO()):
                result = pilot.run(output, cfg)
            self.assertEqual(result["requests"], 61)
            self.assertEqual(result["total_tokens"], 61 * 24)
            self.assertEqual(opener.open.call_count, 61)
            for arm in result["arms"].values():
                self.assertEqual(arm["n"], 12)
                self.assertEqual(arm["correct"], 12)
                self.assertEqual(arm["all_fields_correct"], 12)
                self.assertEqual(arm["sum_consistent"], 12)
            summary = pilot.read(output / "summary.json")
            self.assertEqual(len(summary["paired_cases"]), 72)
            self.assertTrue(all(type(row["same_initial_input"]) is bool for row in summary["paired_cases"]))
            self.assertEqual(sum(row["cached_tokens"] for row in summary["trials"]), 122)
            with self.assertRaises(FileExistsError):
                pilot.run(output, cfg)
            with self.assertRaises(FileExistsError):
                pilot.prepare(output, cfg)
            for path in output.rglob("*.json*"):
                self.assertNotIn(cfg.api_key, path.read_text())

    def test_protocol_failure_stops_batch_and_retains_billed_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pilot"
            cfg = config()
            pilot.prepare(output, cfg)
            opener = Mock()
            opener.open.return_value = response("plain tool text")
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener):
                with self.assertRaises(RuntimeError):
                    pilot.run(output, cfg)
            self.assertEqual(opener.open.call_count, 1)
            usage = pilot.read(output / "usage.json")
            self.assertTrue(usage["failed"])
            self.assertEqual(usage["reported_total_tokens"], 24)
            failure = pilot.read(output / "failure.json")
            self.assertEqual(failure["completed"], [])
            self.assertFalse((output / "summary.json").exists())

    def test_frozen_selection_change_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pilot"
            cfg = config()
            pilot.prepare(output, cfg)
            (output / "rows.json").write_text("[]")
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener") as network:
                with self.assertRaisesRegex(RuntimeError, "rows changed"):
                    pilot.run(output, cfg)
            network.assert_not_called()
            self.assertEqual(pilot.read(output / "usage.json")["attempted_requests"], 0)


if __name__ == "__main__":
    unittest.main()
