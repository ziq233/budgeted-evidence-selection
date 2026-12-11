"""Independent branch-screen audit; never invokes a model or tunes selection.

Current source must match every frozen hash before selector replay. Rendering,
presentation, costs, reference closure, scores and summaries are independently
recounted. Official Concord refreshes are repeated in temporary workspaces.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

from experiments.concord_tree_scoped_20261106.audit import audit_new_projection as audit_scoped_projection

from experiments.concord_tree_generalization_20261106.audit_new import (
    Check, canonical, independent_documents, independent_render, official_replay,
    public_index, read, sha, text_sha, audit_projection as audit_old_projection)


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "runs/concord-tree-scoped-20261106/holdout-v1"
OLD = ("full", "flat_bm25", "source_bundle", "whole_source", "tree_path_closure", "demand_path_witness_refs", "demand_tree_full")
NEW = ("branch_fill_only_refs", "branch_rank_refs", "branch_bound_refs", "branch_title_refs")
STATES = ("initial", "parent_changed", "leaf_changed", "unrelated_changed")
BUDGETS = (1200, 2400, 4800)
MARKER = "Return exactly these answer keys:"
STOP = set("a an the is are was were be been being to of in on at for by with and or as from this that these those it its what which how please return report give using under according decimal integers integer answer answers effective".split())


def independent_view(public):
    """Sort by source first appearance and original-index ancestor address."""
    by_id = {node["id"]: node for node in public["nodes"]}
    position = {node["id"]: index for index, node in enumerate(public["nodes"])}
    source_position = {}
    addresses = {}
    for node in public["nodes"]:
        source_position.setdefault(node["source"], len(source_position))
        cursor, address = node["id"], []
        while cursor is not None:
            address.append(position[cursor])
            cursor = by_id[cursor]["parent"]
        addresses[node["id"]] = (source_position[node["source"]], tuple(reversed(address)))
    return {"question": public["question"],
            "nodes": copy.deepcopy(sorted(public["nodes"], key=lambda node: addresses[node["id"]]))}


def independent_features(text):
    tokens = [token for token in re.findall(r"\w+(?:\.\d+)?", text.casefold()) if token not in STOP]
    return {("word", token) for token in tokens} | {("pair", tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def independent_demands(question, mode):
    lines = [line.strip() for line in question.splitlines() if line.strip()]
    if lines and MARKER in lines[-1]:
        lines[-1] = lines[-1].split(MARKER, 1)[0].strip()
        if not lines[-1]:
            lines.pop()
    return ["\n".join(lines)] if mode == "global_scoped_refs" else lines


def closure(ids, by_id, relationship):
    result = set(ids)
    while True:
        adjacent = set()
        for identifier in result:
            values = by_id[identifier][relationship]
            adjacent.update(values if relationship == "refs" else [] if values is None else [values])
        expanded = result | adjacent
        if expanded == result:
            return result
        result = expanded


def independent_bindings(public, query):
    """Recover header frames from pairwise one-position contrasts."""
    siblings = defaultdict(list)
    headers = {}
    for node in public["nodes"]:
        siblings[node["parent"]].append(node["id"])
        first = re.split(r"[.!?\n]", node["text"], maxsplit=1)[0].casefold()
        headers[node["id"]] = tuple(re.findall(r"[a-z][a-z0-9_-]*|\d+", first))
    query_tokens = set(re.findall(r"[a-z][a-z0-9_-]*|\d+", query.casefold()))
    result = []
    for parent, members in siblings.items():
        frames = defaultdict(set)
        for index, first in enumerate(members):
            left = headers[first]
            for second in members[index + 1:]:
                right = headers[second]
                if len(left) != len(right):
                    continue
                different = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
                if len(different) != 1:
                    continue
                position = different[0]
                if position == 0 or left[position].isdigit() or right[position].isdigit():
                    continue
                frame = left[:position] + ("*",) + left[position + 1:]
                frames[frame].update((first, second))
        for frame, identifiers in sorted(frames.items()):
            position = frame.index("*")
            alternatives = {headers[i][position] for i in identifiers}
            matched = alternatives & query_tokens
            if matched:
                ordered = [i for i in members if i in identifiers]
                result.append({"parent": parent, "frame": list(frame), "members": ordered,
                               "allowed": [i for i in ordered if headers[i][position] in matched],
                               "matched_terms": sorted(matched)})
    return result


def audit_new_projection(public, result, mode, budget, required, check):
    by_id = {node["id"]: node for node in public["nodes"]}
    order = {node["id"]: index for index, node in enumerate(public["nodes"])}
    selected_list, selected = result["selected_ids"], set(result["selected_ids"])
    label = mode + "/" + str(budget)
    check.require(len(selected_list) == len(selected) and selected <= set(by_id), "selection", label + " IDs")
    check.require(selected_list == [node["id"] for node in public["nodes"] if node["id"] in selected], "selection", label + " order")
    check.require(result["mode"] == mode and result["budget"] == budget, "selection", label + " identity")
    raw = independent_render(public, selected)
    cost = len(raw.encode())
    check.require(raw == result["rendered"] and cost == result["charged_bytes"] <= budget, "raw_budget", label)
    demands = independent_demands(public["question"], mode)
    check.require(result["demands"] == demands and result["shared_context"] == "" and bool(demands), "query_demands", label)
    routed = mode != "branch_fill_only_refs"
    novel_required = mode in ("branch_rank_refs", "branch_title_refs")
    whole = mode == "branch_title_refs"
    check.require(result["branch_routing"] is routed and result["requires_novel_query_feature"] is novel_required
                  and result["whole_matched_subtree"] is whole and result["explicit_references_followed"] is True,
                  "ablation_contract", label)
    check.require(result["demand_complete_claimed"] is False and "heuristic" in result["scope_limit"], "claim_boundary", label)
    bindings = [independent_bindings(public, demand) if routed else [] for demand in demands]
    check.require(result["bindings"] == bindings, "independent_binding", label)
    ancestry = {}
    for identifier in by_id:
        chain, cursor = [], identifier
        while cursor is not None:
            chain.append(cursor)
            cursor = by_id[cursor]["parent"]
        ancestry[identifier] = chain
    features = {identifier: independent_features(node["text"]) for identifier, node in by_id.items()}
    counts = Counter(feature for fs in features.values() for feature in fs)
    weights = {feature: math.log(1 + (len(by_id) - count + .5) / (count + .5)) for feature, count in counts.items()}
    queries = [independent_features(demand) & weights.keys() for demand in demands]
    score = lambda fs: math.fsum(weights[feature] for feature in sorted(fs))

    def constraints_for(demand, anchor):
        witnesses, conflicts = set(), []
        for binding in bindings[demand]:
            crossed = set(ancestry[anchor]) & set(binding["members"])
            allowed = set(binding["allowed"])
            if crossed - allowed:
                conflicts.append(sorted(crossed - allowed, key=order.get))
            witnesses.update(crossed & allowed)
        return witnesses, conflicts

    rejected = []
    for demand, query in enumerate(queries):
        items = []
        for anchor in by_id:
            _witnesses, conflicts = constraints_for(demand, anchor)
            if features[anchor] & query and conflicts:
                items.append({"anchor": anchor, "conflicting_branches": conflicts})
        rejected.append(items)
    check.require(result["excluded_anchors"] == rejected, "independent_conflicts", label)
    seen, used = set(), 0
    taken, covered = [set() for _ in demands], [set() for _ in demands]
    for step in result["trace"]:
        demand, anchor = step["demand"], step["anchor"]
        check.require(type(demand) is int and 0 <= demand < len(demands) and anchor in by_id, "demand_trace", label)
        group, added = set(step["group"]), set(step["added"])
        check.require(anchor in group <= set(by_id) and len(group) == len(step["group"]), "demand_trace", "group IDs")
        check.require(set(step["reasons"]) == group and all(isinstance(v, list) and len(v) == len(set(v)) and v for v in step["reasons"].values()),
                      "demand_trace", "all retained reasons charged")
        check.require(anchor not in taken[demand], "demand_trace", "repeated anchor for one demand")
        local = queries[demand] & features[anchor]
        check.require(bool(local), "demand_trace", "empty local match")
        if novel_required and taken[demand]:
            check.require(bool(local - covered[demand]), "stopping_ablation", label)
        witnesses, conflicts = constraints_for(demand, anchor)
        check.require(not conflicts, "branch_conflict", "direct anchor crosses a rejected branch")
        check.require(step["branch_witnesses"] == sorted(witnesses, key=order.get) and step["branch_score"] == len(witnesses), "branch_score", label)
        check.require(witnesses <= group, "branch_witness_charge", label)
        for witness in witnesses:
            check.require("public_branch_witness" in step["reasons"][witness], "branch_witness_charge", witness)
        route = queries[demand] & set().union(*(features[identifier] for identifier in group))
        check.require(step["route_score"] == score(route) and step["local_score"] == score(local), "visible_route_score", label)
        check.require(added == group - seen and len(added) == len(step["added"]), "marginal_cost", "repeated/missing charge")
        incremental = len(independent_render(public, added).encode())
        used += incremental
        check.require(step["incremental_bytes"] == incremental and step["used_bytes"] == used <= budget, "marginal_cost", label)
        for target, reasons in step["reasons"].items():
            for reason in reasons:
                if reason.startswith("explicit_reference_from:"):
                    origin = reason.split(":", 1)[1]
                    check.require(origin in group and target in by_id[origin]["refs"], "reference_reason", label)
                else:
                    check.require(reason in {"anchor", "new_query_feature", "reference_query_witness", "public_branch_witness", "whole_matched_subtree", "whole_branch_ancestor"},
                                  "selection_reason", reason)
        check.require(closure(group, by_id, "refs") == group, "reference_closure", label + " group")
        if whole:
            scope = next((i for i in ancestry[anchor] if i in witnesses), anchor)
            subtree = {identifier for identifier, path in ancestry.items() if scope in path}
            complete = subtree | set(ancestry[scope])
            check.require(complete <= group, "whole_subtree_control", label)
            check.require(all("whole_matched_subtree" in step["reasons"][i] for i in complete), "whole_subtree_control", "whole group reasons")
            check.require(closure(group, by_id, "parent") == group, "ancestor_closure", label)
        seen.update(group)
        taken[demand].add(anchor)
        covered[demand].update(local)
    check.require(seen == selected and used == cost, "demand_trace", "final selected set/cost")
    check.require(closure(selected, by_id, "refs") == selected, "reference_closure", label + " final")
    check.require(set(required) <= set(by_id), "reference_labels", "unknown reference evidence")
    return {"all_required": set(required) <= selected, "required_kept": len(set(required) & selected),
            "required_count": len(set(required)), "missing_ids": sorted(set(required) - selected),
            "selected_ids": selected_list, "charged_bytes": cost,
            "reference_fits": len(independent_render(public, required).encode()) <= budget}

def audit_run(run):
    run = Path(run).resolve()
    check = Check()
    filenames = ("protocol.json", "fixtures.json", "prepared.json", "rows.json", "freshness.json", "summary.json")
    hashes_before = {name: sha(run / name) for name in filenames}
    protocol, fixtures = read(run / "protocol.json"), read(run / "fixtures.json")
    prepared, rows = read(run / "prepared.json"), read(run / "rows.json")
    freshness, summary = read(run / "freshness.json"), read(run / "summary.json")
    cohort = protocol["cohort"]
    check.require(cohort in ("development", "holdout"), "frozen_design", "cohort")
    check.require(protocol["modes"] == list(OLD + NEW) and protocol["states"] == list(STATES) and protocol["budgets"] == list(BUDGETS), "frozen_design", "modes/states/budgets")
    check.require(protocol["model_calls"] == 0 and hashes_before["fixtures.json"] == protocol["fixtures_sha256"], "frozen_design", "calls/fixtures")
    actual_snapshot_files = {str(path.relative_to(run / "code_snapshot")) for path in (run / "code_snapshot").rglob("*") if path.is_file()}
    check.require(actual_snapshot_files == set(protocol["source_hashes"]), "snapshot_files", "extra/missing frozen source")
    for name, digest in protocol["source_hashes"].items():
        check.require(sha(ROOT / name) == sha(run / "code_snapshot" / name) == digest, "source_hash", name)
    for name, digest in protocol["upstream_files"].items():
        check.require(sha(name) == digest, "upstream_hash", name)
    manifest_path = ROOT / "reproductions/concord-migration-contract-20261013/source-manifest.json"
    manifest = read(manifest_path)
    check.require(sha(manifest_path) == protocol["official"]["manifest_sha256"], "official_manifest", "manifest")
    for name, info in manifest["files"].items():
        check.require(sha(manifest_path.parent / "upstream" / name) == info["sha256"], "official_manifest", name)
    check.require(protocol["official"]["verified_files"] == len(manifest["files"]), "official_manifest", "count")
    if cohort == "holdout":
        parent_paths = [Path(name) for name in protocol["upstream_files"] if name.endswith("/protocol.json") and Path(name).parent != PRIOR]
        check.require(len(parent_paths) == 1, "development_freeze", "one frozen development parent")
        parent = read(parent_paths[0])
        check.require(parent["cohort"] == "development", "development_freeze", "parent cohort")
        for key in ("experiments/concord_tree_branch_20261107/selection.py", "experiments/concord_tree_scoped_20261106/presentation.py"):
            check.require(parent["source_hashes"][key] == protocol["source_hashes"][key], "development_freeze", key)
    # Import the producer only after its complete dependency hashes match.
    from .selection import project
    from experiments.concord_tree_synthetic_20261105.screen import BlockContextRuntime
    cases = {case["id"]: case for case in fixtures}
    check.require(len(cases) == len(fixtures) == protocol["base_cases"], "complete_grid", "cases")
    snapshots = {(identifier, state) for identifier in cases for state in STATES}
    entries = {(*key, budget) for key in snapshots for budget in BUDGETS}
    expected_rows = {(*key, mode) for key in entries for mode in OLD + NEW}
    record_index = {(r["case_id"], r["state"], r["budget"]): r for r in prepared}
    row_index = {(r["case_id"], r["state"], r["budget"], r["mode"]): r for r in rows}
    fresh_index = {(r["case_id"], r["state"]): r for r in freshness}
    check.require(set(record_index) == entries and len(prepared) == len(entries), "complete_grid", "prepared")
    check.require(set(row_index) == expected_rows and len(rows) == len(expected_rows), "complete_grid", "rows")
    check.require(set(fresh_index) == snapshots and len(freshness) == len(snapshots), "complete_grid", "freshness")
    prior_records, prior_freshness = {}, {}
    if cohort == "development":
        prior_records = {(row["case_id"], row["state"]): row for row in read(PRIOR / "prepared.json") if row["budget"] == 2400}
        prior_freshness = {(row["case_id"], row["state"]): row for row in read(PRIOR / "freshness.json")}
        check.require(fixtures == read(PRIOR / "fixtures.json"), "development_input", "development cases changed")
    shown_inputs, resource_hashes = {}, {}
    source_validations = changed_sources = 0
    with tempfile.TemporaryDirectory(prefix="concord-scoped-independent-audit-") as temporary:
        for identifier, state in sorted(snapshots):
            case, saved = cases[identifier], fresh_index[identifier, state]
            check.require(set(case["snapshots"]) == set(STATES) == set(case["evaluator"]), "complete_grid", "case states")
            initial, current = case["snapshots"]["initial"], case["snapshots"][state]
            public_index(initial, check)
            public_index(current, check)
            shown = independent_view(current)
            shown_inputs[identifier, state] = shown
            check.require(saved["refreshed_sha256"] == hashlib.sha256(canonical(shown if cohort == "development" else current)).hexdigest(), "public_refresh_hash", identifier + state)
            check.require(saved["shown_sha256"] == hashlib.sha256(canonical(shown)).hexdigest(), "presentation_hash", identifier + state)
            origin = PRIOR if cohort == "development" else run
            if cohort == "development":
                check.require(shown == prior_records[identifier, state]["public"], "development_input", "old actual refreshed public")
                check.require(saved["trace"] == {"reuse_verified_run": str(PRIOR), "case_id": identifier, "state": state}, "development_input", "reuse trace")
            folder = origin / "workspaces" / identifier / state
            source_nodes = defaultdict(list)
            for node in current["nodes"]:
                source_nodes[node["source"]].append(node)
            actual_files = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}
            check.require(actual_files == set(source_nodes), "resource_files", identifier + state)
            orders, actual_texts = {}, {}
            for source, expected_nodes in source_nodes.items():
                text = (folder / source).read_text()
                actual_nodes = json.loads(text)
                check.require(actual_nodes == expected_nodes, "resource_content", source)
                actual_texts[source] = text
                for node in actual_nodes:
                    orders[node["id"]] = tuple(node)
                    if cohort == "holdout":
                        check.require(tuple(node) == tuple(sorted(node)), "source_serialization", "holdout canonical key insertion order")
            docs = independent_documents(current, orders)
            for source, text in docs.items():
                check.require(actual_texts[source] == text, "resource_bytes", source)
                resource_hashes[str((folder / source).relative_to(ROOT))] = text_sha(text)
            replayed = official_replay(initial, current, Path(temporary) / identifier / state, BlockContextRuntime, check, orders)
            expected_trace = prior_freshness[identifier, state]["trace"] if cohort == "development" else saved["trace"]
            check.require(replayed == expected_trace, "official_freshness_trace", identifier + state)
            source_validations += len(replayed)
            changed_sources += sum(trace["changed"] for trace in replayed)
    recounted = []
    for identifier, state, budget in sorted(entries):
        case, record = cases[identifier], record_index[identifier, state, budget]
        public = record["public"]
        public_index(public, check)
        check.require(public == shown_inputs[identifier, state], "common_public", "display order/raw nodes")
        check.require(record["evaluator"] == case["evaluator"][state], "reference_labels", "labels differ")
        check.require(set(record["modes"]) == set(OLD + NEW), "common_public", "mode inventory")
        for name in ("domain", "layout", "structure", "seed"):
            check.require(record[name] == case[name], "fixture_factors", name)
        required = record["evaluator"]["required_ids"]
        check.require(len(required) == len(set(required)), "reference_labels", "duplicate IDs")
        before = canonical(public)
        for mode in OLD + NEW:
            result = record["modes"][mode]
            if mode in ("demand_path_witness_refs", "demand_tree_full"):
                counted = audit_scoped_projection(public, result, mode, budget, required, check)
            elif mode in OLD:
                counted = audit_old_projection(public, result, mode, budget, required, check)
                counted["required_kept"] = counted.pop("required_retained")
                counted["reference_fits"] = counted.pop("reference_evidence_fits")
            else:
                counted = audit_new_projection(public, result, mode, budget, required, check)
            with patch("builtins.open", side_effect=AssertionError("Selector file access")), \
                    patch("pathlib.Path.open", side_effect=AssertionError("Selector file access")), \
                    patch("socket.socket", side_effect=AssertionError("Selector network access")):
                replay = project(public, mode, budget)
            check.require(replay == result, "selector_replay", f"{identifier}/{state}/{budget}/{mode}")
            check.require(canonical(public) == before, "common_public", "mutated input")
            row = {name: record[name] for name in ("case_id", "state", "budget", "domain", "layout", "structure", "seed")}
            row.update({"mode": mode, **counted})
            saved_row = row_index[identifier, state, budget, mode]
            check.require(set(saved_row) == set(row) | {"elapsed_seconds"}, "row_schema", "row fields")
            check.require({key: value for key, value in saved_row.items() if key != "elapsed_seconds"} == row, "independent_row", mode)
            check.require(isinstance(saved_row["elapsed_seconds"], (float, int)) and math.isfinite(saved_row["elapsed_seconds"]) and saved_row["elapsed_seconds"] >= 0,
                          "elapsed_metadata", "invalid duration; not independently reproducible")
            recounted.append(row)
    grouped = defaultdict(list)
    for row in recounted:
        grouped[row["budget"], row["mode"]].append(row)
    rebuilt = {"cohort": cohort, "base_cases": len(cases), "snapshots": len(snapshots), "projections": len(recounted), "model_calls": 0,
               "groups": [{"budget": budget, "mode": mode, "n": len(rs), "all_required": sum(row["all_required"] for row in rs),
                           "reference_fits": sum(row["reference_fits"] for row in rs), "mean_bytes": round(sum(row["charged_bytes"] for row in rs) / len(rs), 2)}
                          for (budget, mode), rs in sorted(grouped.items())]}
    check.require(summary == rebuilt, "independent_summary", "summary differs")
    for name, digest in hashes_before.items():
        check.require(sha(run / name) == digest, "unchanged_artifacts", name)
    for name, digest in protocol["source_hashes"].items():
        check.require(sha(ROOT / name) == digest, "unchanged_source", name)
    for name, digest in resource_hashes.items():
        check.require(sha(ROOT / name) == digest, "unchanged_resources", name)
    own_dependencies = (Path(__file__), ROOT / "experiments/concord_tree_generalization_20261106/audit_new.py", ROOT / "experiments/concord_tree_scoped_20261106/audit.py")
    return {"status": "passed", "cohort": cohort, "run": str(run), "checks": dict(sorted(check.counts.items())),
            "total_checks": sum(check.counts.values()), "input_sha256": hashes_before,
            "auditor_sha256": {str(path.relative_to(ROOT)): sha(path) for path in own_dependencies},
            "frozen_source_files": len(protocol["source_hashes"]), "official_manifest_files": len(manifest["files"]),
            "base_cases": len(cases), "snapshots": len(snapshots), "selector_replays": len(recounted),
            "source_validations": source_validations, "changed_source_validations": changed_sources,
            "resource_files": len(resource_hashes), "resource_sha256": resource_hashes,
            "model_calls": 0, "summary_matches": True,
            "limits": "Specified reference evidence is not a necessity proof or model accuracy. Runtime elapsed_seconds is type-checked, not independently timed. Development reuses and revalidates old refresh workspaces; holdout is replayed from canonical frozen fixtures. No selector tuning is performed by this audit."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit_run(args.run)
    with args.output.open("xb") as handle:
        handle.write(canonical(result) + b"\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("resource_sha256", "checks", "input_sha256", "auditor_sha256")}))
