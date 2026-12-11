"""Repeated-run tests with mocked HTTP only; no provider requests."""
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
    return Config("fake-branch-runner-key", reference["base_url"], reference["model"], False, 3, 4, 1, [])


def answer(value="17", ids=None):
    return {"action": "answer", "path": None,
            "answers": {"total": {"value": value, "evidence_ids": ["rule", "value"] if ids is None else ids}}}


def response(value):
    return io.BytesIO(canonical({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content":
        value if isinstance(value, str) else canonical(value).decode()}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24, "prompt_tokens_details": {"cached_tokens": 2}}}))


def offline(path):
    public = {"question": 'Apply the current rule. Return exactly these answer keys: "total".',
              "nodes": [{"id": "rule", "source": "corpus/a", "parent": None, "text": "Use the stated allocation.", "refs": []},
                        {"id": "value", "source": "corpus/a", "parent": "rule", "text": "Allocation is 17.", "refs": []},
                        {"id": "noise", "source": "corpus/a", "parent": None, "text": "Unrelated note.", "refs": []}]}
    ids = [n["id"] for n in public["nodes"]]
    raw = live.render_nodes(public, ids)
    selection = {"selected_ids": ids, "rendered": raw, "charged_bytes": len(raw.encode())}
    rows = []
    for domain, layout, structure, state in product(("one", "two", "three", "four"), ("grouped", "separate"), live.STRUCTURES, live.STATES):
        rows.append({"case_id": f"{domain}-{layout}-{structure}-s71", "state": state, "domain": domain, "layout": layout,
                     "structure": structure, "seed": 71, "budget": 2400, "public": copy.deepcopy(public),
                     "evaluator": {"answers": {"total": "17"}, "required_ids": ["rule", "value"]},
                     "modes": {arm: copy.deepcopy(selection) for arm in live.ARMS}})
    path.mkdir()
    live.save(path / "prepared.json", rows)
    live.save(path / "fixtures.json", {"offline_mock_only": True})
    live.save(path / "summary.json", {"cohort": "holdout"})
    live.save(path / "protocol.json", {"cohort": "holdout", "source_hashes": {}, "upstream_files": {},
        "fixtures_sha256": live.sha(path / "fixtures.json"), "live_arms": list(live.ARMS), "live_budget": 2400,
        "presentation": "mock common natural order", "live_selection": "mock complete 32-case grid"})
    return rows


def run_mock(path, cfg, values):
    opener = Mock()
    opener.open.side_effect = [response(value) for value in values]
    with patch(HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()):
        result = live.run(path, cfg)
    return result, opener


def ready_gate(root, cfg):
    source, gate = root / "offline", root / "gate"
    offline(source)
    live.prepare_gate(gate, source, cfg)
    result, _ = run_mock(gate, cfg, [answer()] * 32)
    assert result["gate_passed"]
    return source, gate


class RepeatedLiveTests(unittest.TestCase):
    def test_public_grid_and_independent_complete_repeat_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = offline(Path(tmp) / "offline")
            chosen = live.select_rows(rows)
            entries = [live.entry_for(row, "pilot") for row in chosen]
            plan = live.trials_for(entries, live.ARMS, live.PILOT_SEEDS)
            self.assertEqual(len(plan), 384)
            self.assertEqual(len({trial["id"] for trial in plan}), 384)
            expected = {(e["id"], arm) for e in entries for arm in live.ARMS}
            orders = []
            for repeat in (1, 2):
                values = [(t["entry"], t["mode"]) for t in plan if t["repeat"] == repeat]
                self.assertEqual(len(values), 192)
                self.assertEqual(set(values), expected)
                orders.append(values)
            self.assertNotEqual(orders[0], orders[1])
            self.assertEqual([t["repeat"] for t in plan], [1] * 192 + [2] * 192)
            changed = copy.deepcopy(rows)
            for row in changed:
                row["evaluator"], row["modes"] = {}, {}
            self.assertEqual([(r["case_id"], r["state"]) for r in chosen],
                             [(r["case_id"], r["state"]) for r in live.select_rows(changed)])
            for broken in (rows[:-1], rows + [rows[0]]):
                with self.assertRaises(ValueError):
                    live.select_rows(broken)

    def test_messages_schema_and_scoring_are_reused_without_gold_values(self):
        self.assertIs(live.messages_for, live.previous.messages_for)
        self.assertIs(live.schema_for, live.previous.schema_for)
        self.assertIs(live.decode, live.previous.decode)
        self.assertIs(live.score, live.previous.score)
        with tempfile.TemporaryDirectory() as tmp:
            row = offline(Path(tmp) / "offline")[0]
            changed = copy.deepcopy(row)
            changed["evaluator"]["answers"]["total"] = "PRIVATE_GOLD"
            for kind in ("gate", "pilot"):
                first, second = live.entry_for(row, kind), live.entry_for(changed, kind)
                self.assertEqual(first["modes"], second["modes"])
                self.assertEqual(first["schema"], second["schema"])
                self.assertNotIn("PRIVATE_GOLD", canonical(first["modes"]).decode())
                for mode in first["modes"].values():
                    self.assertEqual(mode["messages"][0]["content"].count(live.previous.NUMERIC_INSTRUCTION), 1)
            labels = row["evaluator"]
            self.assertFalse(live.score(answer("17 credits"), labels, {"rule", "value"})["correct"])

    def test_full_384_trial_run_retains_both_repeats_and_actual_payload_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate = ready_gate(root, cfg)
            pilot = root / "pilot"
            prepared = live.prepare(pilot, source, gate, cfg)
            self.assertEqual((prepared["trials"], prepared["max_requests"], prepared["budget_guard"]), (384, 1152, 1400000))
            protocol = live.read(pilot / "protocol.json")
            target = protocol["trials"][0]
            values = [{"action": "read_source", "path": "corpus/a", "answers": None}]
            values.extend(answer("18") if t["id"] == target["id"] else answer() for t in protocol["trials"])
            result, opener = run_mock(pilot, cfg, values)
            self.assertEqual(opener.open.call_count, 385)
            self.assertEqual(result["total_tokens"], 385 * 24)
            summary = live.read(pilot / "summary.json")
            self.assertEqual(len(summary["trials"]), 384)
            self.assertEqual(len(summary["paired_cases"]), 32 * 2 * 15)
            self.assertEqual(len(summary["stability"]["cases"]), 32 * 6)
            self.assertTrue(all(p["same_initial_payload"] and p["same_schema"] and p["same_messages"] for p in summary["paired_cases"]))
            arm = target["mode"]
            self.assertEqual(summary["arms"][arm]["n"], 64)
            self.assertEqual(summary["arms"][arm]["correct"], 63)
            self.assertEqual(summary["by_repeat"]["1"][arm]["correct"], 31)
            self.assertEqual(summary["by_repeat"]["2"][arm]["correct"], 32)
            self.assertEqual(summary["stability"]["arms"][arm]["repeat2_only_correct"], 1)
            self.assertEqual(summary["stability"]["arms"][arm]["both_correct"], 31)
            repeated = next(row for row in summary["stability"]["cases"] if row["entry"] == target["entry"] and row["mode"] == arm)
            self.assertEqual((repeated["repeat1_reads"], repeated["repeat2_reads"], repeated["repeat2_minus_repeat1_tokens"]), (1, 0, -24))
            messages = live.read(pilot / "trials" / target["id"] / "final-messages.json")
            self.assertIn("read_source result (data):", messages[3]["content"])
            self.assertLess(messages[3]["content"].index("[id=rule "), messages[3]["content"].index("[id=value "))
            with self.assertRaises(FileExistsError):
                live.run(pilot, cfg)
            with self.assertRaises(ValueError):
                live.paired(summary["trials"] + [summary["trials"][0]], live.ARMS)
            for path in root.rglob("*.json*"):
                self.assertNotIn(cfg.api_key, path.read_text())

    def test_failed_gate_runs_all_32_and_blocks_formal_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate = root / "offline", root / "gate"
            offline(source)
            prepared = live.prepare_gate(gate, source, cfg)
            self.assertEqual((prepared["trials"], prepared["max_requests"], prepared["budget_guard"]), (32, 32, 150000))
            result, opener = run_mock(gate, cfg, [answer("18")] + [answer()] * 31)
            self.assertEqual(opener.open.call_count, 32)
            self.assertFalse(result["gate_passed"])
            self.assertEqual(result["arms"]["oracle_reference"]["correct"], 31)
            with self.assertRaisesRegex(ValueError, "gate did not pass"):
                live.prepare(root / "pilot", source, gate, cfg)
            self.assertFalse((root / "pilot").exists())

    def test_gate_does_not_execute_source_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            source, gate = root / "offline", root / "gate"
            offline(source)
            live.prepare_gate(gate, source, cfg)
            result, _ = run_mock(gate, cfg, [{"action": "read_source", "path": "corpus/a", "answers": None}] + [answer()] * 31)
            self.assertFalse(result["gate_passed"])
            first = live.read(gate / "summary.json")["trials"][0]
            self.assertEqual(first["read_sources"], [])
            self.assertEqual(first["unexecuted_read_sources"], ["corpus/a"])
            self.assertEqual(first["visible_ids"], ["rule", "value"])
            self.assertEqual(len(live.read(gate / "trials" / first["id"] / "final-messages.json")), 3)

    def test_protocol_errors_stop_and_keep_costs(self):
        for value in ("ordinary text", answer(ids=["noise"]), answer(ids=["rule", "rule"]),
                      {"action": "read_source", "path": "missing", "answers": None}):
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
                self.assertEqual(live.read(gate / "usage.json")["reported_total_tokens"], 24)
                self.assertEqual(live.read(gate / "failure.json")["completed"], [])

    def test_changed_model_endpoint_or_frozen_inputs_prevent_network(self):
        for changed in ({"model": "different"}, {"base_url": "https://wrong.example.invalid/v1"}, None):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root, cfg = Path(tmp), config()
                source, gate = root / "offline", root / "gate"
                offline(source)
                live.prepare_gate(gate, source, cfg)
                if changed is None:
                    (gate / "prepared.json").write_text("[]")
                with patch(HTTP) as network, self.assertRaises(RuntimeError):
                    live.run(gate, cfg if changed is None else replace(cfg, **changed))
                network.assert_not_called()
                self.assertEqual(live.read(gate / "usage.json")["attempted_requests"], 0)

    def test_initial_payload_reconstruction_detects_hash_and_schema_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            _, gate = ready_gate(root, cfg)
            protocol = live.read(gate / "protocol.json")
            trial = protocol["trials"][0]
            entry = next(e for e in live.read(gate / "prepared.json") if e["id"] == trial["entry"])
            folder = gate / "trials" / trial["id"]
            request_file = folder / "call-1" / "requests.jsonl"
            raw = live.read(request_file)
            changed = copy.deepcopy(raw)
            changed["payload"]["messages"][1]["content"] += "TAMPERED"
            request_file.write_bytes(canonical(changed) + b"\n")
            with self.assertRaisesRegex(ValueError, "log hash"):
                live.initial_request(folder, entry, entry["modes"][trial["mode"]], protocol)
            changed = copy.deepcopy(raw)
            changed["payload"]["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"] = ["answer"]
            payload = canonical(changed["payload"])
            changed["payload_sha256"] = live.hashlib.sha256(payload).hexdigest()
            changed["serialized_bytes"] = len(payload)
            request_file.write_bytes(canonical(changed) + b"\n")
            with self.assertRaisesRegex(ValueError, "differs from frozen"):
                live.initial_request(folder, entry, entry["modes"][trial["mode"]], protocol)


if __name__ == "__main__":
    unittest.main()
