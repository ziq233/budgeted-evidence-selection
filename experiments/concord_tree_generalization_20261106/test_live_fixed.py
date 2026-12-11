"""Public-keyed protocol tests; every HTTP call is intercepted, never live."""
import contextlib
import copy
import io
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

from agentip.config import Config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_binding_20261105.wire import parse
from . import live_fixed as live


HTTP = "experiments.concord_tree_binding_20261105.wire.build_opener"


def config():
    prior = live.read(live.REFERENCE)
    return Config("fake-keyed-test-key", prior["base_url"], prior["model"], False, 3, 4, 1, [])


def body(value):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": value if isinstance(value, str) else canonical(value).decode()}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24, "prompt_tokens_details": {"cached_tokens": 2}}}


def response(value):
    return io.BytesIO(canonical(body(value)))


def public(keys=("total",)):
    return {"question": "Apply the supplied rules. Return exactly these answer keys: " + ", ".join(json.dumps(key) for key in keys) + ".",
            "nodes": [{"id": "a", "source": "s", "parent": None, "refs": [], "text": "The value is 17."},
                      {"id": "b", "source": "s", "parent": "a", "refs": [], "text": "The rule applies."}]}


def answer(keys=("total",), value="17", ids=None):
    return {"action": "answer", "path": None,
            "answers": {key: {"value": value, "evidence_ids": ["probe-rule", "probe-values"] if ids is None else ids} for key in keys}}


def complete_probe(path, cfg):
    live.prepare_probe(path, cfg)
    opener = Mock()
    opener.open.side_effect = [response({"action": "read_source", "path": "corpus/probe.txt", "answers": None}), response(answer())]
    with patch(HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()):
        live.run(path, cfg)
    return opener


def make_offline(path, probe):
    sample = live.read(probe / "prepared.json")[0]
    rows = []
    factors = itertools.product(("numeric", "set", "rule"), ("distributed", "together"), (31, 32), live.STATES)
    for domain, layout, seed, state in factors:
        case_id = f"{domain}-{layout}-{seed}"
        evidence = copy.deepcopy(sample["public"])
        key = case_id + "-result"
        evidence["question"] = "Add the applicable values. Return exactly these answer keys: " + json.dumps(key) + "."
        ids = [node["id"] for node in evidence["nodes"]]
        raw = live.previous.render_nodes(evidence, ids)
        selection = {"selected_ids": ids, "rendered": raw, "charged_bytes": len(raw.encode())}
        rows.append({"case_id": case_id, "state": state, "domain": domain, "layout": layout,
                     "seed": seed, "structure": "local_sparse", "budget": 2400,
                     "public": evidence, "evaluator": {"answers": {key: "17"}, "answer_types": {key: "number"}, "required_ids": ids},
                     "modes": {mode: copy.deepcopy(selection) for mode in live.DEFAULT_ARMS}})
    path.mkdir()
    live.save(path / "prepared.json", rows)
    live.save(path / "fixtures.json", {"offline_mock_only": True})
    live.save(path / "protocol.json", {"source_hashes": {}, "fixtures_sha256": live.sha(path / "fixtures.json"),
                                       "scope": "Mock refreshed observations, no model performance claim"})
    return rows


class PublicKeyedProtocolTests(unittest.TestCase):
    def test_public_suffix_is_strict_and_preserves_key_order(self):
        keys = ('name "quoted"', "标签", "zero.1")
        self.assertEqual(live.answer_keys(public(keys)["question"]), keys)
        malformed = ("No explicit output keys.", 'Return exactly these answer keys: "a", "a".',
                     'Return exactly these answer keys: "a". More prose.',
                     'Return exactly these answer keys: "a",',
                     'Return exactly these answer keys: ', 'Return exactly these answer keys: " ".',
                     'Return exactly these answer keys: 7.', 'Return exactly these answer keys: ["a"].',
                     'Return exactly these answer keys: null.',
                     'Return exactly these answer keys: "a". Return exactly these answer keys: "b".')
        for question in malformed:
            with self.subTest(question=question), self.assertRaises(ValueError):
                live.answer_keys(question)
        with self.assertRaises(ValueError):
            live.answer_keys(public(tuple(str(i) for i in range(129)))["question"])

    def test_schema_uses_only_public_keys_and_bounded_values(self):
        evidence = public(("alpha", "beta"))
        schema = live.schema_for(evidence)
        answers = schema["properties"]["answers"]
        self.assertEqual(answers["type"], ["object", "null"])
        self.assertEqual(answers["required"], ["alpha", "beta"])
        self.assertEqual(set(answers["properties"]), {"alpha", "beta"})
        self.assertFalse(answers["additionalProperties"])
        self.assertEqual(answers["properties"]["alpha"]["properties"]["value"]["maxLength"], 128)
        self.assertEqual(schema["then"]["properties"]["answers"], {"type": "null"})
        with self.assertRaisesRegex(ValueError, "public question and nodes only"):
            live.schema_for({**evidence, "evaluator": {"answers": {"private": "secret-label"}}})
        empty = {"selected_ids": [], "rendered": "", "charged_bytes": 0}
        old = live.previous.messages_for(evidence, empty)
        new = live.messages_for(evidence, empty)
        self.assertEqual(old[1], new[1])
        self.assertNotEqual(old[0], new[0])

    def test_actions_exact_keys_bounds_and_visible_unique_citations(self):
        evidence = public(("x", "y"))
        schema = live.schema_for(evidence)
        good = answer(("x", "y"), ids=["a"])
        self.assertEqual(live.decode(good, schema, {"s": {}}, {"a", "b"}, {"a"}), "answer")
        read = {"action": "read_source", "path": "s", "answers": None}
        self.assertEqual(live.decode(read, schema, {"s": {}}, {"a", "b"}, set()), "read_source")
        invalid = [
            {**read, "answers": []}, {**read, "answers": good["answers"]}, {**read, "path": "missing"},
            {**good, "answers": None}, {**good, "path": "s"}, answer(("x",), ids=["a"]),
            answer(("x", "y", "z"), ids=["a"]), answer(("x", "y"), value=" " * 3, ids=["a"]),
            answer(("x", "y"), value="x" * 129, ids=["a"]), answer(("x", "y"), ids=["b"]),
            answer(("x", "y"), ids=["missing"]), answer(("x", "y"), ids=["a", "a"]),
            answer(("x", "y"), ids=[]), {**good, "answers": [{"target": "x", "value": "},{", "evidence_ids": ["a"]}] * 128},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                live.decode(value, schema, {"s": {}}, {"a", "b"}, {"a"})
        # Semantic garbage is not repaired or rejected as a format error.
        garbage = answer(("x", "y"), value="},{", ids=["a"])
        self.assertEqual(live.decode(garbage, schema, {"s": {}}, {"a"}, {"a"}), "answer")
        self.assertFalse(live.score(garbage, {"answers": {"x": "17", "y": "17"}, "required_ids": ["a"]}, {"a"})["correct"])

    def test_duplicate_object_keys_are_rejected_before_decode(self):
        schema = live.schema_for(public())
        duplicate = '{"action":"answer","path":null,"answers":{"total":{"value":"17","evidence_ids":["a"]},"total":{"value":"18","evidence_ids":["a"]}}}'
        with self.assertRaises(ValueError):
            parse(body(duplicate), schema)

    def test_scoring_adapter_preserves_accuracy_and_evidence_separation(self):
        value = answer(ids=["a"])
        labels = {"answers": {"total": "17.0"}, "answer_types": {"total": "number"}, "required_ids": ["a", "b"]}
        grades = live.score(value, labels, {"a", "b"})
        self.assertTrue(grades["correct"])
        self.assertTrue(grades["visible_complete"])
        self.assertFalse(grades["evidence_complete"])
        labels["answer_types"]["total"] = "text"
        self.assertFalse(live.score(value, labels, {"a", "b"})["correct"])
        self.assertEqual(value, answer(ids=["a"]))

    def test_two_call_probe_preserves_costs_raw_object_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, cfg = Path(tmp) / "probe", config()
            opener = complete_probe(output, cfg)
            summary = live.read(output / "summary.json")
            entry = live.read(output / "prepared.json")[0]
            self.assertEqual(opener.open.call_count, 2)
            self.assertTrue(summary["gate_passed"])
            self.assertEqual(summary["total_tokens"], 48)
            self.assertEqual(summary["trials"][0]["result"], answer())
            for request in opener.open.call_args_list:
                payload = json.loads(request.args[0].data)
                self.assertEqual(payload["response_format"]["json_schema"]["schema"], entry["schema"])
            self.assertIn("read_source result", json.loads(opener.open.call_args_list[1].args[0].data)["messages"][-1]["content"])
            with self.assertRaises(FileExistsError):
                live.run(output, cfg)
            with self.assertRaises(FileExistsError):
                live.prepare_probe(output, cfg)
            for path in output.rglob("*.json*"):
                self.assertNotIn(cfg.api_key, path.read_text())

    def test_invalid_responses_stop_without_retry_and_keep_failed_usage(self):
        duplicate = '{"action":"answer","path":null,"answers":{"total":{"value":"17","evidence_ids":["probe-rule"]},"total":{"value":"17","evidence_ids":["probe-rule"]}}}'
        read = {"action": "read_source", "path": "corpus/probe.txt", "answers": None}
        failures = (["ordinary text"], [answer()], [{"action": "read_source", "path": "corpus/probe.txt", "answers": []}],
                    [read, duplicate], [read, {"action": "answer", "path": None, "answers": []}])
        for sequence in failures:
            with self.subTest(sequence=sequence), tempfile.TemporaryDirectory() as tmp:
                output, cfg = Path(tmp) / "probe", config()
                live.prepare_probe(output, cfg)
                opener = Mock()
                opener.open.side_effect = [response(value) for value in sequence]
                with patch(HTTP, return_value=opener), self.assertRaises(RuntimeError):
                    live.run(output, cfg)
                self.assertEqual(opener.open.call_count, len(sequence))
                usage = live.read(output / "usage.json")
                self.assertTrue(usage["failed"])
                self.assertEqual(usage["reported_total_tokens"], 24 * len(sequence))
                self.assertEqual(len(list(output.rglob("responses.jsonl"))), len(sequence))
                self.assertFalse((output / "summary.json").exists())
                with self.assertRaises(FileExistsError):
                    live.run(output, cfg)

    def test_factorial_order_public_isolation_and_each_entry_schema_on_wire(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            probe, offline, output = root / "probe", root / "offline", root / "pilot"
            complete_probe(probe, cfg)
            rows = make_offline(offline, probe)
            self.assertEqual(len(rows), 24)
            altered = copy.deepcopy(rows)
            for row in altered:
                row["evaluator"]["answers"] = {next(iter(row["evaluator"]["answers"])): "PRIVATE_LABEL_NEVER_SENT"}
                row["modes"] = {}
            self.assertEqual([(r["case_id"], r["state"]) for r in live.select_rows(altered, 2400)],
                             [(r["case_id"], r["state"]) for r in live.select_rows(rows, 2400)])
            with self.assertRaises(ValueError):
                live.select_rows(rows[:-1], 2400)
            with patch(HTTP) as network:
                live.prepare(output, offline, probe, config=cfg)
            network.assert_not_called()
            protocol = live.read(output / "protocol.json")
            entries = {entry["id"]: entry for entry in live.read(output / "prepared.json")}
            ids = list(entries)
            rng = random.Random(live.previous.SHUFFLE_SEED)
            rng.shuffle(ids)
            expected = []
            for entry_id in ids:
                order = list(live.previous.DEFAULT_ARMS)
                rng.shuffle(order)
                expected.extend((entry_id, mode) for mode in order)
            self.assertEqual([(t["entry"], t["mode"]) for t in protocol["trials"]], expected)
            self.assertEqual(protocol["max_requests"], 288)
            self.assertEqual(protocol["selection"]["budget"], 2400)
            self.assertEqual(len(set(json.dumps(e["schema"], sort_keys=True) for e in entries.values())), 12)
            for entry in entries.values():
                for arm in entry["modes"].values():
                    self.assertNotIn("evaluator", canonical(arm["messages"]).decode())
            opener = Mock()
            opener.open.side_effect = [response(answer(entries[trial["entry"]]["answer_keys"])) for trial in protocol["trials"]]
            with patch(HTTP, return_value=opener), contextlib.redirect_stdout(io.StringIO()):
                result = live.run(output, cfg)
            self.assertEqual(opener.open.call_count, 96)
            self.assertEqual(result["total_tokens"], 96 * 24)
            for arm in result["arms"].values():
                self.assertEqual((arm["n"], arm["correct"]), (24, 24))
            for trial, request in zip(protocol["trials"], opener.open.call_args_list):
                payload = json.loads(request.args[0].data)
                self.assertEqual(payload["response_format"]["json_schema"]["schema"], entries[trial["entry"]]["schema"])
            self.assertEqual(len(live.read(output / "summary.json")["paired_cases"]), 144)

    def test_changed_prepared_or_schema_cannot_reach_network(self):
        for mutation in ("prepared", "schema"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                output, cfg = Path(tmp) / "probe", config()
                live.prepare_probe(output, cfg)
                if mutation == "prepared":
                    (output / "prepared.json").write_text("[]")
                else:
                    entries = live.read(output / "prepared.json")
                    entries[0]["schema"]["properties"]["answers"]["properties"]["private-key"] = entries[0]["schema"]["properties"]["answers"]["properties"]["total"]
                    (output / "prepared.json").write_bytes(canonical(entries))
                    protocol = live.read(output / "protocol.json")
                    protocol["prepared_sha256"] = live.sha(output / "prepared.json")
                    (output / "protocol.json").write_bytes(canonical(protocol))
                with patch(HTTP) as network, self.assertRaises(RuntimeError):
                    live.run(output, cfg)
                network.assert_not_called()

    def test_old_gate_custom_budget_and_custom_arms_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = Path(tmp), config()
            probe = root / "probe"
            complete_probe(probe, cfg)
            for kwargs in ({"budget": 1200}, {"arms": ("full", "tree_path_closure")}, {"budget": True}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    live.prepare(root / "pilot", root / "missing", probe, config=cfg, **kwargs)
            protocol = live.read(probe / "protocol.json")
            del protocol["schema_contract"]
            (probe / "protocol.json").write_bytes(canonical(protocol))
            with self.assertRaisesRegex(ValueError, "keyed two-call probe has not passed"):
                live.prepare(root / "pilot", root / "missing", probe, config=cfg)


if __name__ == "__main__":
    unittest.main()
