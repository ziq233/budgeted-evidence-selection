"""Offline runner checks; every attempted HTTP call is intercepted."""
import contextlib
import copy
from dataclasses import replace
import io
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agentip.config import Config
from experiments.concord_migration.transport import canonical
from . import live


HTTP = "experiments.concord_tree_binding_20261105.wire.build_opener"


def config():
    reference = live.read(live.compatible.REFERENCE)
    return Config("fake-scoped-runner-test-key", reference["base_url"], reference["model"], False, 3, 4, 1, [])


def answer(value="17", ids=None):
    return {"action": "answer", "path": None,
            "answers": {"total": {"value": value, "evidence_ids": ["rule", "value"] if ids is None else ids}}}


def response(value):
    return io.BytesIO(canonical({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content":
        value if isinstance(value, str) else canonical(value).decode()}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24, "prompt_tokens_details": {"cached_tokens": 2}}}))


def offline(path):
    public = {"question": 'Apply the current rule and report its value. Return exactly these answer keys: "total".',
              "nodes": [{"id": "rule", "source": "corpus/a", "parent": None, "text": "Use the stated allocation.", "refs": []},
                        {"id": "value", "source": "corpus/a", "parent": "rule", "text": "Allocation is 17.", "refs": []},
                        {"id": "noise", "source": "corpus/a", "parent": None, "text": "Unrelated note.", "refs": []}]}
    ids = [node["id"] for node in public["nodes"]]
    raw = live.render_nodes(public, ids)
    selection = {"selected_ids": ids, "rendered": raw, "charged_bytes": len(raw.encode())}
    rows = []
    for domain, layout, structure, state in product(("numeric", "set", "rule"), ("grouped", "separate"), live.STRUCTURES, live.STATES):
        rows.append({"case_id": f"{domain}-{layout}-{structure}-s61", "state": state, "domain": domain,
                     "layout": layout, "structure": structure, "seed": 61, "budget": 2400, "public": copy.deepcopy(public),
                     "evaluator": {"answers": {"total": "17"}, "required_ids": ["rule", "value"]},
                     "modes": {arm: copy.deepcopy(selection) for arm in live.ARMS}})
    path.mkdir()
    live.save(path / "prepared.json", rows)
    live.save(path / "fixtures.json", {"offline_mock_only": True})
    live.save(path / "summary.json", {"cohort": "holdout"})
    live.save(path / "protocol.json", {"cohort": "holdout", "source_hashes": {}, "upstream_files": {},
        "fixtures_sha256": live.sha(path / "fixtures.json"), "live_arms": list(live.ARMS), "live_budget": 2400,
        "presentation": "mock common natural order", "live_selection": "mock complete grid"})
    return rows


def run_mock(path, cfg, values):
    opener = Mock()
    opener.open.side_effect = [response(value) for value in values]
    with patch(HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()):
        result = live.run(path, cfg)
    return result, opener


class ScopedLiveTests(unittest.TestCase):
    def test_complete_grid_is_selected_without_labels_or_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = offline(Path(tmp) / "offline")
            changed = copy.deepcopy(rows)
            for row in changed:
                row["evaluator"] = {"unrelated": "DO_NOT_SEND"}
                row["modes"] = {}
            keys = lambda values: [(r["case_id"], r["state"]) for r in live.select_rows(values)]
            self.assertEqual(keys(rows), keys(changed))
            for broken in (rows[:-1], rows + [rows[0]]):
                with self.assertRaises(ValueError):
                    live.select_rows(broken)

    def test_gate_only_reference_evidence_and_public_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = offline(Path(tmp) / "offline")[0]
            gate = live.entry_for(row, "gate")
            mode = gate["modes"]["oracle_reference"]
            self.assertEqual(mode["selection"]["selected_ids"], ["rule", "value"])
            self.assertNotIn("Unrelated note", mode["messages"][1]["content"])
            self.assertIn("corpus/a", mode["messages"][1]["content"])
            self.assertNotIn('"uniqueItems"', canonical(gate["schema"]).decode())
            changed = copy.deepcopy(row)
            changed["evaluator"]["answers"]["total"] = "DO_NOT_SEND"
            for kind in ("gate", "pilot"):
                before, after = live.entry_for(row, kind), live.entry_for(changed, kind)
                self.assertEqual(before["modes"], after["modes"])
                self.assertEqual(before["schema"], after["schema"])
                self.assertNotIn("DO_NOT_SEND", canonical(after["modes"]).decode())

    def test_gate_then_complete_144_trial_comparison_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate, pilot = root / "offline", root / "gate", root / "pilot"
            offline(source)
            result = live.prepare_gate(gate, source, cfg)
            self.assertEqual((result["trials"], result["max_requests"], result["budget_guard"]), (24, 24, 150000))
            result, opener = run_mock(gate, cfg, [answer()] * 24)
            self.assertTrue(result["gate_passed"])
            self.assertEqual(opener.open.call_count, 24)
            result = live.prepare(pilot, source, gate, cfg)
            self.assertEqual((result["trials"], result["max_requests"], result["budget_guard"]), (144, 432, 600000))
            result, opener = run_mock(pilot, cfg, [answer()] * 144)
            self.assertEqual(opener.open.call_count, 144)
            self.assertEqual(result["total_tokens"], 144 * 24)
            self.assertTrue(all(arm["n"] == 24 and arm["correct"] == 24 for arm in result["arms"].values()))
            self.assertEqual(len(live.read(pilot / "summary.json")["paired_cases"]), 24 * 15)
            with self.assertRaises(FileExistsError):
                live.run(pilot, cfg)
            with self.assertRaises(FileExistsError):
                live.prepare_gate(gate, source, cfg)
            for path in root.rglob("*.json*"):
                self.assertNotIn(cfg.api_key, path.read_text())

    def test_wrong_gate_answer_continues_all_cases_and_blocks_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate = root / "offline", root / "gate"
            offline(source)
            live.prepare_gate(gate, source, cfg)
            result, opener = run_mock(gate, cfg, [answer("18")] + [answer()] * 23)
            self.assertEqual(opener.open.call_count, 24)
            self.assertFalse(result["gate_passed"])
            self.assertEqual(result["arms"]["oracle_reference"]["correct"], 23)
            self.assertFalse((gate / "failure.json").exists())
            with self.assertRaisesRegex(ValueError, "gate did not pass"):
                live.prepare(root / "pilot", source, gate, cfg)
            self.assertFalse((root / "pilot").exists())

    def test_gate_read_is_not_executed_and_does_not_change_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate = root / "offline", root / "gate"
            offline(source)
            live.prepare_gate(gate, source, cfg)
            read_action = {"action": "read_source", "path": "corpus/a", "answers": None}
            result, opener = run_mock(gate, cfg, [read_action] + [answer()] * 23)
            self.assertEqual(opener.open.call_count, 24)
            self.assertFalse(result["gate_passed"])
            metric = live.read(gate / "summary.json")["trials"][0]
            self.assertTrue(metric["incomplete"])
            self.assertEqual(metric["read_sources"], [])
            self.assertEqual(metric["unexecuted_read_sources"], ["corpus/a"])
            self.assertEqual(metric["visible_ids"], ["rule", "value"])
            messages = live.read(gate / "trials" / metric["id"] / "final-messages.json")
            self.assertEqual(len(messages), 3)

    def test_protocol_errors_stop_immediately_and_preserve_cost(self):
        invalid = ["ordinary text", answer(ids=["noise"]), answer(ids=["rule", "rule"]),
                   {"action": "read_source", "path": "missing", "answers": None}]
        for value in invalid:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root, cfg = Path(tmp), config()
                source, gate = root / "offline", root / "gate"
                offline(source)
                live.prepare_gate(gate, source, cfg)
                opener = Mock()
                opener.open.return_value = response(value)
                with patch(HTTP, return_value=opener), self.assertRaises(RuntimeError):
                    live.run(gate, cfg)
                self.assertEqual(opener.open.call_count, 1)
                ledger = live.read(gate / "usage.json")
                self.assertTrue(ledger["failed"])
                self.assertEqual(ledger["reported_total_tokens"], 24)
                self.assertEqual(live.read(gate / "failure.json")["completed"], [])

    def test_frozen_inputs_checked_before_every_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate = root / "offline", root / "gate"
            offline(source)
            live.prepare_gate(gate, source, cfg)
            opener = Mock()
            def change_after_first_request(*args, **kwargs):
                (gate / "prepared.json").write_text("[]")
                return response(answer())
            opener.open.side_effect = change_after_first_request
            with patch(HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "Frozen protocol or inputs"):
                live.run(gate, cfg)
            self.assertEqual(opener.open.call_count, 1)
            self.assertEqual(live.read(gate / "usage.json")["reported_total_tokens"], 24)

    def test_changed_model_or_endpoint_is_rejected_before_network(self):
        for changed in ({"model": "other-model"}, {"base_url": "https://wrong.example.invalid/v1"}):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root, cfg = Path(tmp), config()
                source, gate = root / "offline", root / "gate"
                offline(source)
                live.prepare_gate(gate, source, cfg)
                with patch(HTTP) as network, self.assertRaisesRegex(RuntimeError, "Model or endpoint changed"):
                    live.run(gate, replace(cfg, **changed))
                network.assert_not_called()
                self.assertEqual(live.read(gate / "usage.json")["attempted_requests"], 0)

    def test_pilot_source_read_uses_full_current_document_and_is_billed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate, pilot = root / "offline", root / "gate", root / "pilot"
            offline(source)
            live.prepare_gate(gate, source, cfg)
            run_mock(gate, cfg, [answer()] * 24)
            live.prepare(pilot, source, gate, cfg)
            values = [{"action": "read_source", "path": "corpus/a", "answers": None}, answer(ids=["noise"])] + [answer()] * 143
            result, opener = run_mock(pilot, cfg, values)
            self.assertEqual(opener.open.call_count, 145)
            self.assertEqual(result["total_tokens"], 145 * 24)
            summary = live.read(pilot / "summary.json")
            metric = summary["trials"][0]
            self.assertEqual(metric["requests"], 2)
            self.assertEqual(metric["read_sources"], ["corpus/a"])
            messages = live.read(pilot / "trials" / metric["id"] / "final-messages.json")
            read_result = messages[3]["content"]
            self.assertTrue(read_result.startswith("read_source result (data):\n"))
            self.assertLess(read_result.index("[id=rule "), read_result.index("[id=value "))
            self.assertLess(read_result.index("[id=value "), read_result.index("[id=noise "))


if __name__ == "__main__":
    unittest.main()
