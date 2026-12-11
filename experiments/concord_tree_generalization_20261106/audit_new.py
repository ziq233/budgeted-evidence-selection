"""Independent audit of dynamic public-document selection experiments.

Coverage means completeness of the fixture's specified reference evidence;
it is not a proof that every reference node is logically necessary. The audit
reconstructs costs and parent closure independently, checks actual resources,
and repeats official Concord reads/refreshes in a new temporary workspace.
It never changes the experiment or invokes a model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_MODES = ("full", "flat_bm25", "source_bundle", "whole_source",
                  "flat_path_rank", "tree_path_closure", "flat_path_closure")
EXPECTED_STATES = ("initial", "parent_changed", "leaf_changed", "unrelated_changed")


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Check:
    def __init__(self):
        self.counts = Counter()

    def require(self, predicate, category, detail):
        self.counts[category] += 1
        if not predicate:
            raise AssertionError(f"{category}: {detail}")


def public_index(public, check):
    """Verify the public boundary without calling the production validator."""
    check.require(isinstance(public, dict) and set(public) == {"question", "nodes"}, "public_contract", "only question/nodes allowed")
    check.require(isinstance(public["question"], str), "public_contract", "question must be text")
    check.require(isinstance(public["nodes"], list) and bool(public["nodes"]), "public_contract", "nonempty nodes")
    by_id = {}
    for node in public["nodes"]:
        check.require(isinstance(node, dict) and set(node) == {"id", "parent", "source", "text", "refs"},
                      "public_contract", "node fields must contain no labels/factors")
        check.require(all(isinstance(node[key], str) and node[key] for key in ("id", "source", "text")),
                      "public_contract", "invalid node identity/text")
        check.require(node["id"] not in by_id, "public_contract", "duplicate node")
        check.require(node["parent"] is None or isinstance(node["parent"], str), "public_contract", "parent type")
        check.require(isinstance(node["refs"], list) and all(isinstance(ref, str) for ref in node["refs"]),
                      "public_contract", "reference type")
        check.require(len(node["refs"]) == len(set(node["refs"])), "public_contract", "duplicate references")
        source = Path(node["source"])
        check.require(not source.is_absolute() and ".." not in source.parts, "public_contract", "unsafe source path")
        by_id[node["id"]] = node
    for node in by_id.values():
        parent = node["parent"]
        check.require(parent is None or (parent in by_id and by_id[parent]["source"] == node["source"]),
                      "public_contract", "parent must exist in same source")
        check.require(all(ref in by_id and ref in node["text"] for ref in node["refs"]),
                      "public_contract", "references must be explicit raw text")
    for start in by_id:
        current, seen = start, set()
        while current is not None:
            check.require(current not in seen, "public_contract", "parent cycle")
            seen.add(current)
            current = by_id[current]["parent"]
    return by_id


def independent_render(public, ids):
    requested = set(ids)
    chunks = []
    for node in public["nodes"]:
        if node["id"] in requested:
            parent = "-" if node["parent"] is None else node["parent"]
            refs = ",".join(node["refs"]) if node["refs"] else "-"
            chunks.append(f"[id={node['id']} source={node['source']} parent={parent} refs={refs}]\n{node['text']}\n\n")
    return "".join(chunks)


def independent_documents(public, field_orders=None):
    grouped = defaultdict(list)
    for node in public["nodes"]:
        if field_orders is None:
            ordered = node
        else:
            order = field_orders[node["id"]]
            if len(order) != len(set(order)) or set(order) != set(node):
                raise AssertionError("serialization_order: invalid recorded node field order")
            ordered = {key: node[key] for key in order}
        grouped[node["source"]].append(ordered)
    return {source: json.dumps(nodes, ensure_ascii=False, indent=2) + "\n" for source, nodes in grouped.items()}


def audit_projection(public, result, mode, budget, required, check):
    by_id = public_index(public, check)
    selected_list = result["selected_ids"]
    selected = set(selected_list)
    check.require(len(selected) == len(selected_list) and selected <= set(by_id), "selection", "duplicate/unknown selected ID")
    check.require(selected_list == [node["id"] for node in public["nodes"] if node["id"] in selected],
                  "selection", "selected output order")
    check.require(result["mode"] == mode and result["budget"] == budget, "selection", "mode/budget identity")
    expected_rendered = independent_render(public, selected)
    cost = len(expected_rendered.encode())
    check.require(result["rendered"] == expected_rendered, "raw_render", "selected raw text or metadata changed")
    check.require(result["charged_bytes"] == cost, "byte_cost", "raw evidence/metadata cost differs")
    if mode == "full":
        check.require(selected == set(by_id) and not result["trace"], "full_control", "full control omitted nodes")
    else:
        check.require(cost <= budget, "byte_budget", "limited arm exceeds budget")
        accumulated, used = set(), 0
        for step in result["trace"]:
            added = set(step["added"])
            check.require(step["anchor"] in by_id and bool(added) and not (added & accumulated),
                          "selection_trace", "invalid anchor or repeated charge")
            check.require(added <= set(by_id) and len(added) == len(step["added"]), "selection_trace", "unknown/duplicate added node")
            incremental = len(independent_render(public, added).encode())
            used += incremental
            accumulated.update(added)
            check.require(step["incremental_bytes"] == incremental and step["used_bytes"] == used,
                          "selection_trace", "incremental cost differs")
        check.require(accumulated == selected and used == cost, "selection_trace", "trace differs from final selection")
    if mode in ("tree_path_closure", "flat_path_closure"):
        # A separate relational fixed point verifies closure of the whole
        # retained set, rather than reusing either candidate's path builder.
        ancestors = set(selected)
        while True:
            parents = {by_id[node_id]["parent"] for node_id in ancestors if by_id[node_id]["parent"] is not None}
            expanded = ancestors | parents
            if expanded == ancestors:
                break
            ancestors = expanded
        check.require(ancestors == selected, "ancestor_closure", "retained child lacks its ancestor")
    if mode == "whole_source":
        sources = {by_id[node_id]["source"] for node_id in selected}
        check.require(selected == {node_id for node_id, node in by_id.items() if node["source"] in sources},
                      "whole_source_closure", "partially retained source")
    check.require(set(required) <= set(by_id), "reference_labels", "unknown specified reference ID")
    return {"all_required": set(required) <= selected,
            "required_retained": len(set(required) & selected), "required_count": len(set(required)),
            "missing_ids": sorted(set(required) - selected), "selected_ids": selected_list,
            "charged_bytes": cost,
            "reference_evidence_fits": len(independent_render(public, required).encode()) <= budget}


def official_replay(initial, current, folder, runtime_class, check, field_orders):
    before = independent_documents(initial, field_orders)
    after = independent_documents(current, field_orders)
    check.require(set(before) == set(after), "source_membership", "source set changed")
    check.require([node["id"] for node in initial["nodes"]] == [node["id"] for node in current["nodes"]]
                  and initial["question"] == current["question"], "source_membership", "node identity/order or question changed")
    folder.mkdir(parents=True, exist_ok=False)
    runtime = runtime_class(folder)
    observations, prior = {}, {}
    for source, text in before.items():
        path = folder / source
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as handle:
            handle.write(text)
        block = runtime.read_file(source)
        check.require(block.content == text and block.source_set[0].version == text_sha(text),
                      "official_initial", "initial observation/version mismatch")
        observations[source] = block.id
        prior[source] = {"version": block.source_set[0].version, "content_sha256": text_sha(block.content)}
    for source in before:
        if before[source] != after[source]:
            (folder / source).write_text(after[source])
    nodes, traces = {}, []
    for source, block_id in observations.items():
        block = runtime.validate_before_use(block_id)
        check.require(block.is_valid() and block.content == after[source], "official_refresh", "fresh source text mismatch")
        check.require(block.source_set[0].version == text_sha(after[source]) == runtime.source_version(source),
                      "official_refresh", "current version mismatch")
        for node in json.loads(block.content):
            check.require(node["source"] == source and node["id"] not in nodes, "official_refresh", "duplicate/cross-source node")
            nodes[node["id"]] = node
        traces.append({"source": source, "block_id": block_id, "before": prior[source],
                       "version": block.source_set[0].version, "content_sha256": text_sha(block.content),
                       "changed": before[source] != after[source],
                       "action": block.metadata["last_coherence_action"] if "last_coherence_action" in block.metadata else "unchanged"})
    reconstructed = {"question": initial["question"], "nodes": [nodes[node["id"]] for node in initial["nodes"]]}
    check.require(reconstructed == current, "official_refresh", "reconstructed public document mismatch")
    return traces


def audit_run(run):
    run = Path(run)
    check = Check()
    files = ("protocol.json", "fixtures.json", "prepared.json", "rows.json", "freshness.json", "summary.json")
    before_hashes = {filename: sha(run / filename) for filename in files}
    protocol, fixtures = read(run / "protocol.json"), read(run / "fixtures.json")
    prepared, rows = read(run / "prepared.json"), read(run / "rows.json")
    freshness, summary = read(run / "freshness.json"), read(run / "summary.json")
    check.require(before_hashes["fixtures.json"] == protocol["fixtures_sha256"], "frozen_hash", "fixtures")
    check.require(protocol["modes"] == list(EXPECTED_MODES) and protocol["states"] == list(EXPECTED_STATES),
                  "frozen_design", "modes or states changed")
    for name, digest in protocol["source_hashes"].items():
        check.require(sha(run / "code_snapshot" / name) == digest, "frozen_snapshot", name)
        check.require(sha(ROOT / name) == digest, "current_source", name)
    manifest_path = ROOT / "reproductions/concord-migration-contract-20261013/source-manifest.json"
    manifest = read(manifest_path)
    check.require(sha(manifest_path) == protocol["official"]["manifest_sha256"], "official_manifest", "manifest hash")
    for name, info in manifest["files"].items():
        path = ROOT / "reproductions/concord-migration-contract-20261013/upstream" / name
        check.require(sha(path) == info["sha256"], "official_manifest", name)
    # Only after all recorded hashes match do we load and replay code.
    from .selection import project
    from experiments.concord_tree_synthetic_20261105.screen import BlockContextRuntime
    case_by_id = {case["id"]: case for case in fixtures}
    check.require(len(case_by_id) == len(fixtures) == protocol["base_cases"], "complete_grid", "case count/duplicates")
    expected_snapshots = {(case_id, state) for case_id in case_by_id for state in protocol["states"]}
    expected_records = {(case_id, state, budget) for case_id, state in expected_snapshots for budget in protocol["budgets"]}
    expected_rows = {(*key, mode) for key in expected_records for mode in protocol["modes"]}
    records_by_key = {(r["case_id"], r["state"], r["budget"]): r for r in prepared}
    rows_by_key = {(r["case_id"], r["state"], r["budget"], r["mode"]): r for r in rows}
    freshness_by_key = {(r["case_id"], r["state"]): r for r in freshness}
    check.require(set(records_by_key) == expected_records and len(prepared) == len(expected_records), "complete_grid", "prepared grid")
    check.require(set(rows_by_key) == expected_rows and len(rows) == len(expected_rows), "complete_grid", "row grid")
    check.require(set(freshness_by_key) == expected_snapshots and len(freshness) == len(expected_snapshots), "complete_grid", "freshness grid")
    resource_hashes, refreshed_inputs, observed_field_orders = {}, {}, set()
    with tempfile.TemporaryDirectory(prefix="concord-independent-refresh-audit-") as tmp:
        temp = Path(tmp)
        for case_id, state in sorted(expected_snapshots):
            case = case_by_id[case_id]
            check.require(set(case["snapshots"]) == set(protocol["states"]) == set(case["evaluator"]), "complete_grid", "fixture states")
            initial, current = case["snapshots"]["initial"], case["snapshots"][state]
            public_index(initial, check)
            public_index(current, check)
            # The original adapter did not sort JSON object keys. The saved
            # fixture uses canonical key order, so retain the actual source
            # document's field order after independently checking its parsed
            # nodes against the frozen public snapshot. No raw-byte drift is
            # accepted: exact serialization and recorded hashes are checked.
            expected_source_nodes = defaultdict(list)
            for node in current["nodes"]:
                expected_source_nodes[node["source"]].append(node)
            folder = run / "workspaces" / case_id / state
            actual_files = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}
            check.require(actual_files == set(expected_source_nodes), "resource_files", "missing or unexpected workspace file")
            raw_documents, field_orders = {}, {}
            for source, expected_nodes in expected_source_nodes.items():
                text = (folder / source).read_text()
                actual_nodes = json.loads(text)
                check.require(actual_nodes == expected_nodes, "resource_bytes", "parsed source differs from current public snapshot")
                raw_documents[source] = text
                for node in actual_nodes:
                    check.require(node["id"] not in field_orders, "serialization_order", "duplicate node in actual resources")
                    field_orders[node["id"]] = tuple(node)
                    observed_field_orders.add(tuple(node))
            docs = independent_documents(current, field_orders)
            for source, text in docs.items():
                check.require(raw_documents[source] == text, "resource_bytes", "source serializer differs from recorded field order")
                resource_hashes[str((folder / source).relative_to(run))] = text_sha(text)
            replayed = official_replay(initial, current, temp / case_id / state, BlockContextRuntime, check, field_orders)
            check.require(replayed == freshness_by_key[case_id, state]["sources"], "freshness_trace", f"{case_id}/{state}")
            refreshed_inputs[case_id, state] = hashlib.sha256(canonical(current)).hexdigest()
    recounted = []
    flat_tree_same = 0
    for key in sorted(expected_records):
        case_id, state, budget = key
        record, case = records_by_key[key], case_by_id[case_id]
        current = record["public"]
        public_index(current, check)
        check.require(current == case["snapshots"][state], "public_identity", "prepared public differs from refreshed snapshot")
        check.require(record["evaluator"] == case["evaluator"][state], "reference_labels", "prepared labels differ")
        check.require(set(record["modes"]) == set(protocol["modes"]), "common_input", "missing arm")
        for name in ("domain", "seed", "layout", "structure"):
            check.require(record[name] == case[name], "fixture_factors", name)
        required = record["evaluator"]["required_ids"]
        check.require(len(required) == len(set(required)), "reference_labels", "duplicate reference IDs")
        original = canonical(current)
        for mode in protocol["modes"]:
            stored = record["modes"][mode]
            counted = audit_projection(current, stored, mode, budget, required, check)
            with patch("builtins.open", side_effect=AssertionError("Selector file access")), \
                    patch("pathlib.Path.open", side_effect=AssertionError("Selector path access")), \
                    patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("Selector API access")):
                actual = project(current, mode, budget)
            check.require(canonical(current) == original, "common_input", "selector changed input")
            check.require(actual == stored, "selector_replay", f"{case_id}/{state}/{budget}/{mode}")
            row = {field: record[field] for field in ("case_id", "state", "domain", "seed", "layout", "structure", "budget")}
            row.update({"mode": mode, **counted})
            saved = rows_by_key[case_id, state, budget, mode]
            check.require({k: v for k, v in saved.items() if k != "elapsed_seconds"} == row,
                          "row_recount", f"{case_id}/{state}/{budget}/{mode}")
            check.require(isinstance(saved["elapsed_seconds"], (float, int)) and saved["elapsed_seconds"] >= 0,
                          "timing_field", "invalid saved elapsed time")
            recounted.append(row)
        tree, flat = record["modes"]["tree_path_closure"], record["modes"]["flat_path_closure"]
        check.require({k: v for k, v in tree.items() if k != "mode"} == {k: v for k, v in flat.items() if k != "mode"},
                      "flat_tree_equivalence", f"{case_id}/{state}/{budget}")
        flat_tree_same += 1
    groups = defaultdict(list)
    for row in recounted:
        groups[row["budget"], row["mode"]].append(row)
    expected_summary = {"base_cases": len(fixtures), "snapshots": len(freshness), "rows": len(rows),
                        "source_validations": sum(len(item["sources"]) for item in freshness),
                        "changed_sources": sum(source["changed"] for item in freshness for source in item["sources"]),
                        "flat_tree_identical_projections": flat_tree_same, "provider_requests": 0,
                        "groups": [{"budget": budget, "mode": mode, "n": len(group),
                                    "all_required": sum(row["all_required"] for row in group),
                                    "reference_evidence_fits": sum(row["reference_evidence_fits"] for row in group),
                                    "mean_bytes": round(sum(row["charged_bytes"] for row in group) / len(group), 2)}
                                   for (budget, mode), group in sorted(groups.items())]}
    check.require(summary == expected_summary, "summary_recount", "aggregate mismatch")
    for name, digest in before_hashes.items():
        check.require(sha(run / name) == digest, "read_only", "artifact changed during audit")
    for name, digest in resource_hashes.items():
        check.require(sha(run / name) == digest, "read_only", "resource changed during audit")
    for name, digest in protocol["source_hashes"].items():
        check.require(sha(ROOT / name) == digest, "read_only", "source changed during audit")
    return {"status": "passed", "scope": "Independent dynamic offline artifact audit",
            "metric": "Specified reference evidence completeness; not proof of logical necessity or model accuracy.",
            "provider_requests": 0, "old_artifacts_changed": False,
            "source_files_verified": len(protocol["source_hashes"]), "official_files_verified": len(manifest["files"]),
            "source_refresh_replays": len(freshness), "resource_files_verified": len(resource_hashes),
            "selector_replays": len(rows), "flat_tree_identical_projections": flat_tree_same,
            "common_public_sha256": [{"case_id": case_id, "state": state, "sha256": digest}
                                     for (case_id, state), digest in sorted(refreshed_inputs.items())],
            "artifact_sha256": before_hashes, "resource_sha256": resource_hashes,
            "source_document_field_orders": [list(order) for order in sorted(observed_field_orders)],
            "serialization_note": "Original source JSON preserves generator insertion order, while frozen fixture JSON sorts keys. Audit verifies raw workspace documents against parsed public snapshots and uses their recorded field order to reconstruct initial source bytes; fixture JSON bytes alone are insufficient for that byte-level replay.",
            "checks_total": sum(check.counts.values()), "checks": dict(sorted(check.counts.items())),
            "summary": expected_summary,
            "limitations": "Does not independently prove the semantic necessity of reference labels, external task representativeness, algorithm novelty, model accuracy, or token savings."}


def main(run, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Audit output already exists")
    result = audit_run(run)
    result["audit_source_sha256"] = sha(Path(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(canonical(result) + b"\n")
    print(json.dumps({"status": result["status"], "checks": result["checks_total"],
                      "source_refresh_replays": result["source_refresh_replays"],
                      "selector_replays": result["selector_replays"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.run, args.output)
