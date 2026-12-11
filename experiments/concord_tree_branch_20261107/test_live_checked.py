"""Required check text is a new protocol, not value repair or extra scoring."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import live as original
from . import live_checked as live
from . import test_live as fixtures


def answer(value="17", check="The rule selects the stated allocation 17; result = 17.", ids=None):
    result = fixtures.answer(value, ids)
    result["answers"]["total"] = {"check": check, **result["answers"]["total"]}
    return result


def run_mock(path, cfg, values):
    opener = Mock()
    opener.open.side_effect = [fixtures.response(value) for value in values]
    with patch(fixtures.HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()):
        result = live.run(path, cfg)
    return result, opener


class CheckedReaderTests(unittest.TestCase):
    def test_schema_and_local_decode_strictly_require_bounded_nonblank_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = fixtures.offline(Path(tmp) / "offline")[0]
            schema = live.schema_for(row["public"])
            item = schema["properties"]["answers"]["properties"]["total"]
            self.assertEqual(item["required"], ["check", "value", "evidence_ids"])
            self.assertEqual(item["properties"]["check"], {"type": "string", "minLength": 1, "maxLength": 800})
            self.assertFalse(item["additionalProperties"])
            sources, nodes = {"corpus/a": {}}, {"rule", "value", "noise"}
            self.assertEqual(live.decode(answer(), schema, sources, nodes, {"rule", "value"}), "answer")
            self.assertEqual(live.decode({"action": "read_source", "path": "corpus/a", "answers": None}, schema, sources, nodes, set()), "read_source")
            invalid = [answer(check=""), answer(check=" \n "), answer(check="x" * 801),
                       answer(check=4), fixtures.answer(), answer(ids=["noise"]), answer(ids=["rule", "rule"])]
            for value in invalid:
                with self.subTest(value=value), self.assertRaises(ValueError):
                    live.decode(value, schema, sources, nodes, {"rule", "value"})
            live.decode(answer(check="x" * 800), schema, sources, nodes, {"rule", "value"})

    def test_common_message_has_one_consistent_interface_and_no_gold_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = fixtures.offline(Path(tmp) / "offline")
            for row in rows:
                changed = copy.deepcopy(row)
                changed["evaluator"]["answers"]["total"] = "PRIVATE_GOLD_NOT_IN_PROMPT"
                for kind in ("gate", "pilot"):
                    before, after = original.entry_for(row, kind), live.entry_for(row, kind)
                    self.assertEqual(after["modes"], live.entry_for(changed, kind)["modes"])
                    self.assertEqual(after["public"], before["public"])
                    for mode in after["modes"]:
                        old, new = before["modes"][mode], after["modes"][mode]
                        self.assertEqual(old["selection"], new["selection"])
                        self.assertEqual(old["messages"][1:], new["messages"][1:])
                        content = new["messages"][0]["content"]
                        self.assertNotIn("Each key maps to {value, evidence_ids}.", content)
                        self.assertEqual(content.count("Each key maps to {check, value, evidence_ids}."), 1)
                        self.assertEqual(content.count(live.CHECK_INSTRUCTION), 1)
                        self.assertEqual(content.count(live.previous.NUMERIC_INSTRUCTION), 1)
                        self.assertEqual(content.replace(live.CHECK_INSTRUCTION, "").replace(
                            "Each key maps to {check, value, evidence_ids}.", "Each key maps to {value, evidence_ids}."), old["messages"][0]["content"])

    def test_check_is_not_executed_interpreted_or_rewarded(self):
        self.assertIs(live.score, original.score)
        labels = {"answers": {"total": "17"}, "required_ids": ["rule", "value"]}
        visible = {"rule", "value"}
        first = live.score(answer(check="EXPRESSION_NOT_EXECUTED: 1 / 0"), labels, visible)
        second = live.score(answer(check="17 + 1 = 999"), labels, visible)
        self.assertEqual(first, second)
        self.assertTrue(first["correct"])
        self.assertFalse(live.score(answer("18", check="The correct result is 17."), labels, visible)["correct"])
        self.assertFalse(live.score(answer("17 credits"), labels, visible)["correct"])

    def test_full_checked_gate_and_384_trials_keep_new_tags_and_both_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate, pilot = root / "offline", root / "gate", root / "pilot"
            fixtures.offline(source)
            live.prepare_gate(gate, source, cfg)
            result, opener = run_mock(gate, cfg, [answer()] * 32)
            self.assertTrue(result["gate_passed"])
            self.assertEqual(opener.open.call_count, 32)
            protocol = live.read(gate / "protocol.json")
            self.assertEqual(protocol["schema_contract"], "public-answer-object-checked-v1")
            self.assertEqual(protocol["contract"], "branch-checked-reader-two-repeats-v1")
            own = str(Path(live.__file__).resolve().relative_to(live.ROOT))
            self.assertEqual(protocol["source_hashes"][own], live.sha(live.__file__))
            self.assertEqual(live.sha(gate / "code_snapshot" / own), live.sha(live.__file__))
            prepared = live.prepare(pilot, source, gate, cfg)
            self.assertEqual((prepared["trials"], prepared["max_requests"], prepared["budget_guard"]), (384, 1152, 1400000))
            plan = live.read(pilot / "protocol.json")["trials"]
            entries = live.read(pilot / "prepared.json")
            self.assertEqual(plan, original.trials_for(entries, original.ARMS, original.PILOT_SEEDS))
            values = [answer(check="Rule selects 17." if t["repeat"] == 1 else "Allocation = 17.") for t in plan]
            result, opener = run_mock(pilot, cfg, values)
            self.assertEqual(opener.open.call_count, 384)
            self.assertEqual(result["total_tokens"], 384 * 24)
            summary = live.read(pilot / "summary.json")
            self.assertEqual(len(summary["trials"]), 384)
            self.assertEqual(len(summary["paired_cases"]), 960)
            self.assertTrue(all(row["correctness"] == "both_correct" and not row["same_result"] for row in summary["stability"]["cases"]))
            self.assertTrue(all(row["same_initial_payload"] for row in summary["stability"]["cases"]))
            self.assertIn("check", summary["trials"][0]["result"]["answers"]["total"])

    def test_valid_wrong_value_collects_all_32_and_blocks_formal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate = root / "offline", root / "gate"
            fixtures.offline(source)
            live.prepare_gate(gate, source, cfg)
            result, opener = run_mock(gate, cfg, [answer("18")] + [answer()] * 31)
            self.assertEqual(opener.open.call_count, 32)
            self.assertFalse(result["gate_passed"])
            with self.assertRaisesRegex(ValueError, "gate did not pass"):
                live.prepare(root / "pilot", source, gate, cfg)

    def test_missing_blank_or_ordinary_text_stops_after_one_billed_response(self):
        for value in (fixtures.answer(), answer(check=" "), "ordinary text"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root, cfg = Path(tmp), fixtures.config()
                source, gate = root / "offline", root / "gate"
                fixtures.offline(source)
                live.prepare_gate(gate, source, cfg)
                opener = Mock()
                opener.open.return_value = fixtures.response(value)
                with patch(fixtures.HTTP, return_value=opener), self.assertRaises(RuntimeError):
                    live.run(gate, cfg)
                self.assertEqual(opener.open.call_count, 1)
                self.assertEqual(live.read(gate / "usage.json")["reported_total_tokens"], 24)

    def test_preceding_gate_cannot_authorize_checked_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate = fixtures.ready_gate(root, cfg)
            with self.assertRaisesRegex(ValueError, "Unsupported frozen execution contract"):
                live.prepare(root / "pilot", source, gate, cfg)
            self.assertFalse((root / "pilot").exists())


if __name__ == "__main__":
    unittest.main()
