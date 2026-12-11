"""Mutation tests for the independent audit; no model calls."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import audit_new
from . import offline


def fixture():
    public = {"question": "Which numeric limit applies to target equipment?", "nodes": [
        {"id": "a-root", "parent": None, "source": "corpus/a.json", "refs": [],
         "text": "Equipment base limit is 10 units."},
        {"id": "a-leaf", "parent": "a-root", "source": "corpus/a.json", "refs": [],
         "text": "Target equipment adds 2 units to its inherited base limit."},
        {"id": "b-root", "parent": None, "source": "corpus/b.json", "refs": [],
         "text": "Administrative review occurs in 9 hours."},
    ]}
    snapshots = {state: copy.deepcopy(public) for state in offline.STATES}
    snapshots["parent_changed"]["nodes"][0]["text"] = "Equipment base limit is 20 units."
    snapshots["leaf_changed"]["nodes"][1]["text"] = "Target equipment adds 3 units to its inherited base limit."
    snapshots["unrelated_changed"]["nodes"][2]["text"] = "Administrative review occurs in 11 hours."
    return {"id": "audit-fixture", "domain": "audit", "seed": 1, "layout": "parent_context",
            "structure": "local_sparse", "snapshots": snapshots,
            "evaluator": {state: {"required_ids": ["a-root", "a-leaf"], "answer": answer}
                          for state, answer in zip(offline.STATES, ("12", "22", "13", "12"))}}


def small_run(folder):
    with patch("experiments.concord_tree_generalization_20261106.fixtures.build_suite", return_value=[fixture()]), \
            contextlib.redirect_stdout(io.StringIO()):
        offline.run(folder)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


class IndependentDynamicAudit(unittest.TestCase):
    def test_complete_refresh_and_selector_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "run"
            small_run(folder)
            with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("Unexpected API")):
                result = audit_new.audit_run(folder)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["provider_requests"], 0)
            self.assertEqual(result["source_refresh_replays"], 4)
            self.assertEqual(result["resource_files_verified"], 8)
            self.assertEqual(result["selector_replays"], 84)
            self.assertEqual(result["flat_tree_identical_projections"], 12)
            self.assertIn("not proof of logical necessity", result["metric"])

    def test_public_contract_rejects_hidden_labels_and_invalid_links(self):
        original = fixture()["snapshots"]["initial"]
        for level in ("public", "node"):
            public = copy.deepcopy(original)
            (public if level == "public" else public["nodes"][0])["gold_answer"] = "secret-label"
            with self.subTest(level=level), self.assertRaisesRegex(AssertionError, "public_contract"):
                audit_new.public_index(public, audit_new.Check())
        for field, value in (("parent", "absent"), ("refs", ["missing"]), ("source", "../outside.json")):
            public = copy.deepcopy(original)
            public["nodes"][1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, "public_contract"):
                audit_new.public_index(public, audit_new.Check())

    def test_parent_closure_check_is_independent_of_selector_replay(self):
        public = fixture()["snapshots"]["initial"]
        rendered = audit_new.independent_render(public, ["a-leaf"])
        size = len(rendered.encode())
        result = {"mode": "tree_path_closure", "budget": 2000, "selected_ids": ["a-leaf"],
                  "rendered": rendered, "charged_bytes": size,
                  "trace": [{"anchor": "a-leaf", "added": ["a-leaf"],
                             "incremental_bytes": size, "used_bytes": size}]}
        with self.assertRaisesRegex(AssertionError, "ancestor_closure"):
            audit_new.audit_projection(public, result, "tree_path_closure", 2000,
                                       ["a-root", "a-leaf"], audit_new.Check())

    def test_render_cost_counts_public_metadata_and_utf8(self):
        public = fixture()["snapshots"]["initial"]
        public["nodes"][1]["text"] += " 中文证据。"
        rendered = audit_new.independent_render(public, ["a-leaf"])
        actual = len(rendered.encode())
        raw_only = len(public["nodes"][1]["text"].encode())
        self.assertGreater(actual, raw_only)
        result = {"mode": "flat_bm25", "budget": 2000, "selected_ids": ["a-leaf"],
                  "rendered": rendered, "charged_bytes": raw_only, "trace": []}
        with self.assertRaisesRegex(AssertionError, "byte_cost"):
            audit_new.audit_projection(public, result, "flat_bm25", 2000, [], audit_new.Check())

    def test_saved_row_and_workspace_corruption_are_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "run"
            small_run(folder)
            rows_path = folder / "rows.json"
            original = rows_path.read_bytes()
            rows = audit_new.read(rows_path)
            rows[0]["required_retained"] += 1
            write_json(rows_path, rows)
            with self.assertRaisesRegex(AssertionError, "row_recount"):
                audit_new.audit_run(folder)
            rows_path.write_bytes(original)
            source = folder / "workspaces/audit-fixture/parent_changed/corpus/a.json"
            source.write_text(source.read_text().replace("20 units", "77 units"))
            with self.assertRaisesRegex(AssertionError, "resource_bytes"):
                audit_new.audit_run(folder)

    def test_stale_version_and_snapshot_hash_are_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "run"
            small_run(folder)
            trace_path = folder / "freshness.json"
            original = trace_path.read_bytes()
            trace = audit_new.read(trace_path)
            trace[1]["sources"][0]["version"] = "obsolete"
            write_json(trace_path, trace)
            with self.assertRaisesRegex(AssertionError, "freshness_trace"):
                audit_new.audit_run(folder)
            trace_path.write_bytes(original)
            protocol = audit_new.read(folder / "protocol.json")
            source = next(iter(protocol["source_hashes"]))
            snapshot = folder / "code_snapshot" / source
            snapshot.write_bytes(snapshot.read_bytes() + b"\n# altered snapshot\n")
            with self.assertRaisesRegex(AssertionError, "frozen_snapshot"):
                audit_new.audit_run(folder)

    def test_audit_result_never_overwrites_an_existing_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "audit.json"
            output.write_text("preserved")
            with self.assertRaises(FileExistsError):
                audit_new.main(Path(temporary) / "absent-run", output)
            self.assertEqual(output.read_text(), "preserved")


if __name__ == "__main__":
    unittest.main()
