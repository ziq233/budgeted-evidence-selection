"""The new version adds one common instruction, never repairs model values."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import live as original
from . import live_numeric as live
from . import test_live as fixtures


def run_mock(path, cfg, values):
    opener = Mock()
    opener.open.side_effect = [fixtures.response(value) for value in values]
    with patch(fixtures.HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()):
        result = live.run(path, cfg)
    return result, opener


class NumericInstructionTests(unittest.TestCase):
    def test_one_instruction_is_common_to_every_gate_and_pilot_arm_without_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = fixtures.offline(Path(tmp) / "offline")
            for row in rows:
                changed = copy.deepcopy(row)
                changed["evaluator"]["answers"]["total"] = "PRIVATE_LABEL_DO_NOT_SEND"
                for kind in ("gate", "pilot"):
                    before, after = original.entry_for(row, kind), live.entry_for(row, kind)
                    private = live.entry_for(changed, kind)
                    self.assertEqual(before["schema"], after["schema"])
                    self.assertEqual(after["modes"], private["modes"])
                    self.assertEqual(before["public"], after["public"])
                    for arm in after["modes"]:
                        old, new = before["modes"][arm], after["modes"][arm]
                        self.assertEqual(old["selection"], new["selection"])
                        self.assertEqual(old["messages"][1:], new["messages"][1:])
                        system = new["messages"][0]["content"]
                        self.assertEqual(system.count(live.NUMERIC_INSTRUCTION), 1)
                        self.assertEqual(system.replace(live.NUMERIC_INSTRUCTION, ""), old["messages"][0]["content"])
                        self.assertNotIn("PRIVATE_LABEL_DO_NOT_SEND", system)

    def test_units_remain_wrong_and_failed_gate_cannot_prepare_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate = root / "offline", root / "gate"
            fixtures.offline(source)
            live.prepare_gate(gate, source, cfg)
            result, opener = run_mock(gate, cfg, [fixtures.answer("17 credits")] + [fixtures.answer()] * 23)
            self.assertEqual(opener.open.call_count, 24)
            self.assertFalse(result["gate_passed"])
            summary = live.read(gate / "summary.json")
            self.assertEqual(summary["trials"][0]["result"]["answers"]["total"]["value"], "17 credits")
            self.assertEqual(summary["arms"]["oracle_reference"]["correct"], 23)
            with self.assertRaisesRegex(ValueError, "gate did not pass"):
                live.prepare(root / "pilot", source, gate, cfg)
            self.assertFalse((root / "pilot").exists())

    def test_same_schema_decode_and_scorer_without_numeric_repair(self):
        self.assertIs(live.schema_for, original.schema_for)
        self.assertIs(live.decode, original.decode)
        self.assertIs(live.score, original.score)
        labels = {"answers": {"total": "17"}, "required_ids": ["rule", "value"]}
        self.assertFalse(live.score(fixtures.answer("17 credits"), labels, {"rule", "value"})["correct"])
        self.assertFalse(live.score(fixtures.answer("17.0"), labels, {"rule", "value"})["correct"])
        labels["answer_types"] = {"total": "number"}
        self.assertTrue(live.score(fixtures.answer("17.0"), labels, {"rule", "value"})["correct"])
        self.assertFalse(live.score(fixtures.answer("17 credits"), labels, {"rule", "value"})["correct"])

    def test_new_gate_freezes_own_source_and_preserves_formal_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate, pilot = root / "offline", root / "gate", root / "pilot"
            fixtures.offline(source)
            live.prepare_gate(gate, source, cfg)
            result, _ = run_mock(gate, cfg, [fixtures.answer()] * 24)
            self.assertTrue(result["gate_passed"])
            protocol = live.read(gate / "protocol.json")
            self.assertNotEqual(protocol["contract"], original.CONTRACT)
            self.assertEqual(protocol["contract"], live.CONTRACT)
            name = str(Path(live.__file__).resolve().relative_to(live.ROOT))
            self.assertEqual(protocol["source_hashes"][name], live.sha(live.__file__))
            self.assertEqual(live.sha(gate / "code_snapshot" / name), live.sha(live.__file__))
            prepared = live.prepare(pilot, source, gate, cfg)
            self.assertEqual(prepared["trials"], 144)
            self.assertEqual(prepared["max_requests"], 432)
            formal = live.read(pilot / "protocol.json")
            entries = live.read(pilot / "prepared.json")
            self.assertEqual(formal["trials"], original.trials_for(entries, original.ARMS, original.ORDER_SEED))
            self.assertEqual(formal["budget_guard"], 600000)
            live.verify(pilot, formal, live.sha(pilot / "protocol.json"))

    def test_old_gate_contract_cannot_authorize_new_formal_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate = root / "offline", root / "old-gate"
            fixtures.offline(source)
            original.prepare_gate(gate, source, cfg)
            fixtures.run_mock(gate, cfg, [fixtures.answer()] * 24)
            with self.assertRaisesRegex(ValueError, "Unsupported frozen execution contract"):
                live.prepare(root / "pilot", source, gate, cfg)

    def test_invalid_json_stops_new_batch_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), fixtures.config()
            source, gate = root / "offline", root / "gate"
            fixtures.offline(source)
            live.prepare_gate(gate, source, cfg)
            opener = Mock()
            opener.open.return_value = fixtures.response("ordinary text")
            with patch(fixtures.HTTP, return_value=opener), self.assertRaises(RuntimeError):
                live.run(gate, cfg)
            self.assertEqual(opener.open.call_count, 1)
            self.assertEqual(live.read(gate / "usage.json")["reported_total_tokens"], 24)


if __name__ == "__main__":
    unittest.main()
