"""Generic protocol tests. Every model call is intercepted by an HTTP mock."""
import contextlib
import copy
import io
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agentip.config import Config
from experiments.concord_migration.transport import canonical
from . import live


def config():
    prior = live.read(live.REFERENCE)
    return Config("fake-generalization-test-key", prior["base_url"], prior["model"], False, 3, 4, 1, [])


def response(value):
    return io.BytesIO(canonical({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": value if isinstance(value, str) else canonical(value).decode()}}],
                               "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24, "prompt_tokens_details": {"cached_tokens": 2}}}))


def answer(target="total", value="17", ids=None):
    return {"action": "answer", "path": None, "answers": [{"target": target, "value": value, "evidence_ids": ids or ["probe-rule", "probe-values"]}]}


def complete_probe(path, cfg):
    live.prepare_probe(path, cfg)
    opener = Mock()
    opener.open.side_effect = [response({"action": "read_source", "path": "corpus/probe.txt", "answers": []}), response(answer())]
    with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener), contextlib.redirect_stdout(io.StringIO()):
        live.run(path, cfg)
    return opener


def make_offline(path, probe):
    sample = live.read(probe / "prepared.json")[0]
    public = sample["public"]
    raw = live.render_nodes(public, [node["id"] for node in public["nodes"]])
    selection = {"selected_ids": [node["id"] for node in public["nodes"]], "rendered": raw, "charged_bytes": len(raw.encode())}
    rows = []
    for domain, layout, seed, state in itertools.product(("numeric", "set", "rule"), ("distributed", "together"), (31, 32), live.STATES):
        rows.append({"case_id": f"{domain}-{layout}-{seed}", "state": state, "domain": domain, "layout": layout,
                     "seed": seed, "structure": "local_sparse", "budget": 1200,
                     "public": copy.deepcopy(public), "evaluator": copy.deepcopy(sample["evaluator"]),
                     "modes": {mode: copy.deepcopy(selection) for mode in live.DEFAULT_ARMS}})
    path.mkdir()
    live.save(path / "prepared.json", rows)
    live.save(path / "fixtures.json", {"offline_test_fixture": True})
    live.save(path / "protocol.json", {"source_hashes": {}, "scope": "mock offline adapter, no model performance claim"})
    return rows


class GenericProtocolTests(unittest.TestCase):
    def test_variable_answer_count_and_seen_evidence(self):
        sources = {"s": {}}
        nodes = {"a", "b", "c"}
        for count in (1, 2, 5):
            value = {"action": "answer", "path": None, "answers": [{"target": f"target-{i}", "value": "choice", "evidence_ids": ["a"]} for i in range(count)]}
            self.assertEqual(live.decode(value, sources, nodes, {"a"}), "answer")
        for ids in (["b"], ["missing"], ["a", "a"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                live.decode(answer(ids=ids), sources, nodes, {"a"})

    def test_action_and_target_uniqueness(self):
        cases = [
            {"action": "read_source", "path": "s", "answers": answer(ids=["a"])["answers"]},
            {"action": "read_source", "path": "missing", "answers": []},
            {"action": "answer", "path": "s", "answers": answer(ids=["a"])["answers"]},
            {"action": "answer", "path": None, "answers": []},
            {"action": "answer", "path": None, "answers": answer(ids=["a"])["answers"] * 2},
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                live.decode(value, {"s": {}}, {"a"}, {"a"})

    def test_only_explicit_numeric_type_normalizes_values(self):
        self.assertFalse(live.equivalent("1.0", "1", "text"))
        self.assertTrue(live.equivalent("1.0", "1", "number"))
        self.assertFalse(live.equivalent("1e0", "1", "number"))
        self.assertTrue(live.equivalent(" RULE_A ", "rule_a", "text"))
        self.assertFalse(live.equivalent("b,a", "a,b", "text"))
        with self.assertRaises(ValueError):
            live.equivalent("a", "a", "guess")

    def test_answer_accuracy_is_separate_from_evidence_coverage(self):
        value = answer(ids=["a"])
        result = live.score(value, {"answers": {"total": "17"}, "required_ids": ["a", "b"]}, {"a", "b"})
        self.assertTrue(result["correct"])
        self.assertTrue(result["visible_complete"])
        self.assertFalse(result["evidence_complete"])
        value["answers"][0]["value"] = "18"
        self.assertFalse(live.score(value, {"answers": {"total": "17"}, "required_ids": ["a"]}, {"a"})["correct"])

    def test_probe_success_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "probe"
            cfg = config()
            opener = complete_probe(output, cfg)
            summary = live.read(output / "summary.json")
            self.assertEqual(opener.open.call_count, 2)
            self.assertTrue(summary["gate_passed"])
            self.assertEqual(summary["total_tokens"], 48)
            with self.assertRaises(FileExistsError):
                live.run(output, cfg)
            with self.assertRaises(FileExistsError):
                live.prepare_probe(output, cfg)

    def test_bad_text_and_unseen_citations_stop_without_retry(self):
        for value in ("ordinary text", answer()):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "probe"
                cfg = config()
                live.prepare_probe(output, cfg)
                opener = Mock()
                opener.open.return_value = response(value)
                with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener):
                    with self.assertRaises(RuntimeError):
                        live.run(output, cfg)
                self.assertEqual(opener.open.call_count, 1)
                self.assertTrue(live.read(output / "usage.json")["failed"])
                self.assertEqual(live.read(output / "usage.json")["reported_total_tokens"], 24)

    def test_full_factorial_preparation_and_one_mock_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config()
            probe = root / "probe"
            complete_probe(probe, cfg)
            offline = root / "offline"
            rows = make_offline(offline, probe)
            altered = copy.deepcopy(rows)
            for row in altered:
                row["evaluator"] = {"answers": {"unused": "DO_NOT_SEND"}, "required_ids": []}
                row["modes"] = {}
            self.assertEqual([(r["case_id"], r["state"]) for r in live.select_rows(altered, 1200)],
                             [(r["case_id"], r["state"]) for r in live.select_rows(rows, 1200)])
            with self.assertRaises(ValueError):
                live.select_rows(rows[:-1], 1200)
            output = root / "pilot"
            result = live.prepare(output, offline, probe, 1200, config=cfg)
            self.assertEqual(result["trials"], 96)
            opener = Mock()
            opener.open.side_effect = [response(answer()) for _ in range(96)]
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener", return_value=opener), contextlib.redirect_stdout(io.StringIO()):
                result = live.run(output, cfg)
            self.assertEqual(opener.open.call_count, 96)
            self.assertEqual(result["total_tokens"], 96 * 24)
            for arm in result["arms"].values():
                self.assertEqual(arm["n"], 24)
                self.assertEqual(arm["correct"], 24)
            self.assertEqual(len(live.read(output / "summary.json")["paired_cases"]), 144)
            for path in output.rglob("*.json*"):
                self.assertNotIn(cfg.api_key, path.read_text())

    def test_frozen_source_evidence_change_prevents_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "probe"
            cfg = config()
            live.prepare_probe(output, cfg)
            (output / "prepared.json").write_text("[]")
            with patch("experiments.concord_tree_binding_20261105.wire.build_opener") as network:
                with self.assertRaisesRegex(RuntimeError, "Frozen protocol or prepared"):
                    live.run(output, cfg)
            network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
