"""Freeze and compare flat-source postings with every saved routed projection.

The reference is the old frozen selected positions, source directory and raw
history, not a call to the routed selector. Its full messages are reconstructed
independently using the documented omission rendering. No model is invoked.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from experiments.concord_demand.projection import GUIDE
from .source_flat import project


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "runs/concord-tree-binding-followup-20261105"
COHORTS = ("development-v2", "structural-v1")
OUTPUT = ROOT / "runs/concord-tree-generalization-20261106/previous-equivalence-v1"
OWN_FILES = ("source_flat.py", "test_source_flat.py", "audit_previous.py")


def read(path):
    return json.loads(path.read_text())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(canonical(data) + b"\n")


def reconstruct(record, statistics):
    """Recreate the old routed messages without using its project function."""
    parts = {int(i): values for i, values in record["parts"].items()}
    positions = {tuple(entry["position"]) for entry in record["positions"]}
    kept = set(map(tuple, statistics["kept_positions"]))
    if not kept <= positions:
        raise ValueError("Saved selection contains unavailable positions")
    omitted = positions - kept
    messages = copy.deepcopy(record["stock"])
    for index, values in parts.items():
        hidden = [part for j, part in enumerate(values) if (index, j) in omitted]
        if hidden:
            sources = sorted({source for part in hidden for source, _ in part["scope"]["sources"]})
            messages[index]["content"] = "".join(part["text"] for j, part in enumerate(values)
                                                   if (index, j) not in omitted)
            messages[index]["content"] += "\n[Not loaded from: " + "; ".join(sources) + "]\n"
    if omitted:
        if messages[0]["role"] != "system":
            raise ValueError("Expected initial system message")
        messages[0]["content"] += GUIDE
    nav = statistics["navigation"]
    messages[nav["inventory_index"]]["content"] = nav["content"]
    return messages


def freeze(output):
    output.mkdir(parents=True, exist_ok=False)
    baseline = read(OLD / "structural-v1/protocol.json")
    # The structural cohort contains the complete common selector dependency
    # list. Freeze current copies and separately verify each original snapshot.
    sources = {name: sha(ROOT / name) for name in baseline["source_hashes"]}
    for name in OWN_FILES:
        path = Path(__file__).parent / name
        sources[str(path.relative_to(ROOT))] = sha(path)
    test_fixture = ROOT / "experiments/concord_tree_binding_followup_20261105/test_projection.py"
    sources[str(test_fixture.relative_to(ROOT))] = sha(test_fixture)
    initializer = Path(__file__).parent / "__init__.py"
    if initializer.exists():
        sources[str(initializer.relative_to(ROOT))] = sha(initializer)
    inputs, old_hashes, drift = {}, {}, {}
    for cohort in COHORTS:
        folder = OLD / cohort
        protocol = read(folder / "protocol.json")
        if sha(folder / "fixtures.json") != protocol["fixtures_sha256"]:
            raise ValueError("Frozen fixture hash mismatch: " + cohort)
        for filename in ("protocol.json", "fixtures.json", "prepared.json", "rows.json", "summary.json"):
            path = folder / filename
            inputs[str(path.relative_to(ROOT))] = sha(path)
        old_hashes[cohort] = protocol["source_hashes"]
        drift[cohort] = []
        for name, expected in protocol["source_hashes"].items():
            if sha(folder / "code_snapshot" / name) != expected:
                raise ValueError("Original frozen snapshot differs: " + cohort + "/" + name)
            if sha(ROOT / name) != expected:
                drift[cohort].append(name)
    allowed_drift = {"experiments/concord_tree_binding_followup_20261105/structural_fixtures.py",
                     "experiments/concord_tree_binding_followup_20261105/test_structural_fixtures.py"}
    if any(set(files) - allowed_drift for files in drift.values()):
        raise ValueError("Original selector dependency changed")
    manifest_path = ROOT / "reproductions/concord-migration-contract-20261013/source-manifest.json"
    manifest = read(manifest_path)
    official_hashes = {}
    for name, value in manifest["files"].items():
        path = ROOT / "reproductions/concord-migration-contract-20261013/upstream" / name
        if sha(path) != value["sha256"]:
            raise ValueError("Official source changed: " + name)
        official_hashes[str(path.relative_to(ROOT))] = value["sha256"]
    sources.update(official_hashes)
    protocol = {"scope": "Exhaustive previous-corpus representation-equivalence audit; no model calls and no new-task generalization claim.",
                "cohorts": list(COHORTS), "expected_rows": 12*2 + 108*3,
                "source_hashes": sources, "input_sha256": inputs,
                "old_snapshot_hashes": old_hashes, "old_current_nonselector_drift": drift,
                "reference": "Saved item_routed_bundle positions and navigation; messages independently reconstructed from frozen raw observations. The old project function is never invoked.",
                "candidate": "Independent flat component table and source/term postings with identical public matching, witnesses, ordering and budget semantics.",
                "required_equalities": ["kept_positions", "full_messages", "charged_bytes", "source_item_decisions"],
                "score_equality": "Exact floating score equality is recorded diagnostically; only source/item selections, raw input and costs establish representation equivalence.",
                "provider_requests": 0, "no_retry": True, "no_fallback": True}
    save(output / "protocol.json", protocol)
    for name, expected in sources.items():
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Source changed during freeze: " + name)
        destination = output / "code_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(content)
    return protocol


def decision_trace(trace):
    return [{key: value for key, value in item.items() if key not in ("route_score", "local_score")}
            for item in trace]


def run(output):
    protocol = freeze(output)
    rows, diagnostics = [], []
    for cohort in COHORTS:
        folder = OLD / cohort
        old_protocol = read(folder / "protocol.json")
        prepared = read(folder / "prepared.json")
        old_rows = {(row["case"], row["budget"], row["mode"]): row for row in read(folder / "rows.json")}
        expected_count = (12 if cohort == "development-v2" else 108) * len(old_protocol["budgets"])
        if len(prepared) != expected_count:
            raise ValueError("Unexpected old prepared size: " + cohort)
        for record in prepared:
            parts = {int(i): values for i, values in record["parts"].items()}
            old = record["modes"]["item_routed_bundle"]["statistics"]
            reference_messages = reconstruct(record, old)
            original = canonical([record["stock"], parts])
            with patch("experiments.concord_tree_binding_followup_20261105.projection.project",
                       side_effect=AssertionError("Old routed selector was called")), \
                    patch("builtins.open", side_effect=AssertionError("Candidate external file read")), \
                    patch("pathlib.Path.open", side_effect=AssertionError("Candidate external path read")), \
                    patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("Candidate API call")):
                messages, stats = project(record["stock"], parts, budget=record["budget"])
            if canonical([record["stock"], parts]) != original:
                raise AssertionError("Candidate changed public input")
            positions = {tuple(entry["position"]): entry["id"] for entry in record["positions"]}
            selected = set(map(tuple, stats["kept_positions"]))
            if not selected <= set(positions):
                raise AssertionError("Candidate selected an unavailable observation")
            body_bytes = sum(len(parts[i][j]["text"].encode()) for i, j in selected)
            if stats["old_kept_bytes"] != body_bytes or stats["charged_bytes"] != body_bytes + old["navigation_bytes"]:
                raise AssertionError("Candidate raw evidence or directory cost mismatch")
            if stats["charged_bytes"] > record["budget"]:
                raise AssertionError("Candidate exceeded byte budget")
            old_row = old_rows[record["case"]["id"], record["budget"], "item_routed_bundle"]
            saved_kept = sorted(positions[tuple(position)] for position in old["kept_positions"])
            if saved_kept != old_row["kept_ids"]:
                raise AssertionError("Old row does not match saved reference positions")
            equalities = {
                "kept_positions": selected == set(map(tuple, old["kept_positions"])),
                "full_messages": canonical(messages) == canonical(reference_messages),
                "charged_bytes": stats["charged_bytes"] == old["charged_bytes"],
                "source_item_decisions": decision_trace(stats["item_trace"]) == decision_trace(old["item_trace"]),
            }
            rows.append({"cohort": cohort, "case": record["case"]["id"], "budget": record["budget"],
                         "factors": record["case"]["factors"], "equalities": equalities,
                         "all_equivalent": all(equalities.values()),
                         "exact_score_trace_equal": canonical(stats["item_trace"]) == canonical(old["item_trace"]),
                         "candidate_kept_ids": sorted(positions[position] for position in selected),
                         "reference_kept_ids": saved_kept, "candidate_bytes": stats["charged_bytes"],
                         "reference_bytes": old["charged_bytes"],
                         "candidate_messages_sha256": hashlib.sha256(canonical(messages)).hexdigest(),
                         "reference_messages_sha256": hashlib.sha256(canonical(reference_messages)).hexdigest()})
            diagnostics.append({"cohort": cohort, "id": record["id"], "candidate_statistics": stats,
                                "reference_statistics_sha256": hashlib.sha256(canonical(old)).hexdigest()})
    if len(rows) != protocol["expected_rows"]:
        raise ValueError("Not all previous records were compared")
    for name, expected in {**protocol["source_hashes"], **protocol["input_sha256"]}.items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen input/source changed during audit: " + name)
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["budget"]].append(row)
    summary = {"status": "equivalent" if all(row["all_equivalent"] for row in rows) else "not_equivalent",
               "provider_requests": 0, "rows": len(rows),
               "equivalent_rows": sum(row["all_equivalent"] for row in rows),
               "exact_score_trace_equal_rows": sum(row["exact_score_trace_equal"] for row in rows),
               "source_files_frozen": len(protocol["source_hashes"]),
               "groups": [{"cohort": cohort, "budget": budget, "n": len(group),
                           "equivalent": sum(row["all_equivalent"] for row in group),
                           "messages_equal": sum(row["equalities"]["full_messages"] for row in group)}
                          for (cohort, budget), group in sorted(groups.items())],
               "interpretation": "If selections, full messages and charged bytes are identical, the previous advantage cannot be attributed to requiring a tree data structure: a source-aware flat postings implementation realizes the same policy. This does not rule out other hierarchical policies or assess runtime performance.",
               "reference_limit": "Previous fixtures are reused diagnostic evidence, not new independent test tasks. No provider tokens were consumed."}
    save(output / "rows.json", rows)
    save(output / "diagnostics.json", diagnostics)
    save(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
