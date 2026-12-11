"""Read-only, label-assisted diagnosis of the already-observed development set.

This script does not choose new evidence using labels, call a model, or change
the frozen benchmark. It independently replays the old public-text policy and
uses fixture labels only afterwards to explain its failures. The JSON output
is created exclusively and an existing destination is an error.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from experiments.concord_demand.projection import candidate_blocks
from experiments.concord_tree_binding_20261105.projection import public_components
from experiments.concord_tree_frontier_20261105.projection import _scoring
from experiments.concord_tree_identity_20261105.projection import source_navigation


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/concord-tree-conditional-aggregate-20261105-v1"
FROZEN = ROOT / "runs/concord-tree-binding-benchmark-20261105-v2"
DEFAULT_OUTPUT = ROOT / "runs/concord-tree-binding-followup-20261105/diagnosis-existing.json"
MODES = ("flat_bundle_nav", "tree_bundle_nav")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(candidates, components, scoring, allowance, mode, ids, required):
    """Recompute ranks without calling the frozen selector's project function."""
    available = set(range(len(components)))
    counts = Counter()
    used = 0
    selected = []
    steps = []
    details = []
    for group in components:
        first = candidates[group[0]]
        source = first["scope"]["sources"][0][0]
        details.append({
            "ids": [ids[tuple(candidates[i]["position"])] for i in group],
            "positions": [list(candidates[i]["position"]) for i in group],
            "source": source,
            "cost_bytes": sum(candidates[i]["bytes"] for i in group),
            "terms": sorted(set().union(*(set(scoring["overlaps"][i]) for i in group))),
            "parent_factor": scoring["parents"][first["branch"]]["tree_factor"]
                if mode == "tree_bundle_nav" else 1.0,
            "identity_matched": source in scoring["matches"],
            "max_block_score": max(scoring["scores"][i] for i in group),
            "latest_position": max(candidates[i]["position"][0] for i in group),
        })

    def metrics(k):
        d = details[k]
        gain = sum(scoring["weights"][term] / (1 + counts[term]) for term in d["terms"])
        density = gain / d["cost_bytes"] * d["parent_factor"]
        rank = (not d["identity_matched"], -density, -d["max_block_score"],
                -d["latest_position"], k)
        return gain, density, rank

    def candidate_view(k):
        gain, density, rank = metrics(k)
        d = details[k]
        return {"component": k, "ids": d["ids"], "source": d["source"],
                "cost_bytes": d["cost_bytes"], "query_terms": d["terms"],
                "gain": gain, "weighted_gain_per_byte": density,
                "parent_factor": d["parent_factor"], "rank": list(rank),
                "identity_matched": d["identity_matched"],
                "contains_required": bool(set(d["ids"]) & required),
                "affordable": d["cost_bytes"] <= allowance - used}

    while available:
        affordable = [k for k in available if details[k]["cost_bytes"] <= allowance - used
                      and metrics(k)[0] > 0]
        if not affordable:
            break
        chosen = min(affordable, key=lambda k: metrics(k)[2])
        before = candidate_view(chosen)
        alternatives = [candidate_view(k) for k in available
                        if set(details[k]["ids"]) & required and k != chosen]
        alternatives.sort(key=lambda d: d["rank"])
        steps.append({"step": len(steps) + 1, "remaining_before": allowance - used,
                      "selected": before, "required_alternatives": alternatives})
        selected.append(chosen)
        used += details[chosen]["cost_bytes"]
        counts.update(details[chosen]["terms"])
        available.remove(chosen)
    kept = {block_id for k in selected for block_id in details[k]["ids"]}
    missing_components = [candidate_view(k) for k in sorted(available)
                          if set(details[k]["ids"]) & required]
    for item in missing_components:
        item["initial_gain"] = sum(scoring["weights"][term] for term in item["query_terms"])
        item["final_global_term_counts"] = {term: counts[term] for term in item["query_terms"]}
    return {"kept_ids": sorted(kept), "missing_ids": sorted(required - kept),
            "selected_components": selected, "used_bytes": used,
            "remaining_bytes": allowance - used, "steps": steps,
            "missing_components": missing_components, "component_details": details}


def diagnose(output):
    if output.exists():
        raise FileExistsError(f"Diagnosis output already exists: {output}")
    paths = [BASE / "prepared.json", BASE / "fixtures.json", FROZEN / "prepared.json",
             FROZEN / "rows.json", FROZEN / "protocol.json"]
    input_hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    protocol = read(FROZEN / "protocol.json")
    for name, expected in protocol["source_hashes"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    base = [case for case in read(BASE / "prepared.json") if case["budget"] == 2400]
    fixtures = {case["id"]: case for case in read(BASE / "fixtures.json")}
    frozen = {case["id"]: case for case in read(FROZEN / "prepared.json")}
    rows = {(row["case"], row["mode"]): row for row in read(FROZEN / "rows.json")}
    if len(base) != 12:
        raise ValueError("Expected twelve previously observed development cases")
    results = []
    for case in base:
        fixture = fixtures[case["id"]]
        parts = {int(key): value for key, value in case["observation_parts"].items()}
        stock = case["modes"]["stock"]["messages"]
        candidates, _ = candidate_blocks(stock, parts)
        components, edges = public_components(candidates)
        nav = source_navigation(stock, parts)
        scoring = _scoring(candidates, case["question"], nav)
        ids = {tuple(item["position"]): item["id"] for item in case["block_position_ids"]}
        # Everything above uses only public messages/text/provenance. Labels
        # enter below for diagnostics; they never change the replay ranks.
        required = set(fixture["evaluator"]["fact_ids"] + fixture["evaluator"]["decision_ids"])
        pairs = list(zip(fixture["evaluator"]["decision_ids"], fixture["evaluator"]["fact_ids"]))
        component_of = {ids[tuple(candidates[i]["position"])]: k
                        for k, group in enumerate(components) for i in group}
        required_components = {component_of[block_id] for block_id in required}
        closure = {ids[tuple(candidates[i]["position"])]
                   for k in required_components for i in components[k]}
        candidate_by_id = {ids[tuple(c["position"])]: c for c in candidates}
        needed_cost = sum(candidate_by_id[block_id]["bytes"] for block_id in required)
        closure_cost = sum(candidate_by_id[block_id]["bytes"] for block_id in closure)
        allowance = case["budget"] - nav["extra_bytes"]
        observed_pairs = {frozenset((ids[tuple(edge["condition_position"])],
                                    ids[tuple(edge["value_position"])])) for edge in edges}
        expected_pairs = {frozenset(pair) for pair in pairs}
        incident_extra_edges = sorted([sorted(pair) for pair in observed_pairs
                                       if pair & required and pair not in expected_pairs])
        relation = {"target_pairs": [list(pair) for pair in pairs],
                    "target_pairs_connected": sum(component_of[a] == component_of[b] for a, b in pairs),
                    "target_direct_edges_present": sum(pair in observed_pairs for pair in expected_pairs),
                    "extra_edges_incident_to_required": incident_extra_edges,
                    "required_block_bytes": needed_cost, "closure_bytes": closure_cost,
                    "group_inflation_bytes": closure_cost - needed_cost,
                    "closure_extra_ids": sorted(closure - required),
                    "body_budget": allowance,
                    "all_required_and_dependency_closure_fit": closure_cost <= allowance}
        for mode in MODES:
            replayed = replay(candidates, components, scoring, allowance, mode, ids, required)
            old = frozen[case["id"]]["modes"][mode]["statistics"]
            row = rows[(case["id"], mode)]
            if replayed["kept_ids"] != row["kept_ids"] or replayed["used_bytes"] != old["old_kept_bytes"]:
                raise AssertionError(f"Independent rank replay differs: {case['id']} {mode}")
            if replayed["selected_components"] != [step["component"] for step in old["bundle_trace"]]:
                raise AssertionError("Independent selection order differs")
            if [[list(candidates[i]["position"]) for i in group] for group in components] != old["components"]:
                raise AssertionError("Dependency grouping differs from frozen artifact")
            kept = set(replayed["kept_ids"])
            selected_nonrequired = kept - required
            nonrequired_cost = sum(candidate_by_id[block_id]["bytes"] for block_id in selected_nonrequired)
            non_target_sources = sorted({candidate_by_id[block_id]["scope"]["sources"][0][0]
                                         for block_id in kept} - set(fixture["evaluator"]["query_target_sources"]))
            displacement_steps = [step["step"] for step in replayed["steps"]
                                  if not step["selected"]["contains_required"]
                                  and any(alt["affordable"] and alt["gain"] > 0
                                          for alt in step["required_alternatives"])]
            failures = []
            if relation["target_pairs_connected"] < len(pairs):
                failures.append("missing_dependency_link")
            if incident_extra_edges:
                failures.append("extra_dependency_link_incident_to_required")
            if closure_cost > needed_cost:
                failures.append("dependency_group_inflation")
            if closure_cost > allowance:
                failures.append("necessary_dependency_closure_exceeds_budget")
            if replayed["missing_ids"] and closure_cost <= allowance:
                failures.append("ranking_or_greedy_selection_omits_feasible_required_groups")
            if displacement_steps:
                failures.append("unneeded_group_selected_while_required_group_affordable")
            if non_target_sources:
                failures.append("non_target_source_selected")
            results.append({"case": case["id"], "mode": mode, "factors": case["factors"],
                            "question": case["question"], "relation_diagnosis": relation,
                            "classes": failures, "all_required": not replayed["missing_ids"],
                            "selected_nonrequired_ids": sorted(selected_nonrequired),
                            "selected_nonrequired_bytes": nonrequired_cost,
                            "selected_non_target_sources": non_target_sources,
                            "displacement_steps": displacement_steps,
                            "counterfactual_drop_unneeded_add_all_required_fits": needed_cost <= allowance,
                            "replay": replayed})
    summary = {}
    for mode in MODES:
        subset = [result for result in results if result["mode"] == mode]
        summary[mode] = {
            "cases": len(subset), "all_required": sum(result["all_required"] for result in subset),
            "classes": dict(Counter(label for result in subset for label in result["classes"])),
            "all_target_pairs_correctly_connected": all(result["relation_diagnosis"]["target_pairs_connected"] == 3
                                                       and not result["relation_diagnosis"]["extra_edges_incident_to_required"]
                                                       for result in subset),
            "group_inflation_bytes": sum(result["relation_diagnosis"]["group_inflation_bytes"] for result in subset),
            "required_closure_fits_count": sum(result["relation_diagnosis"]["all_required_and_dependency_closure_fit"]
                                               for result in subset),
            "all_missing_groups_have_positive_final_gain": all(group["gain"] > 0 for result in subset
                                                                 for group in result["replay"]["missing_components"]),
        }
    for name, initial in input_hashes.items():
        if digest(ROOT / name) != initial:
            raise ValueError("Frozen input changed during diagnosis: " + name)
    result = {"status": "passed_offline_diagnosis", "scope": "Previously observed twelve-case development set only",
              "development_set_already_observed": True, "model_requests": 0,
              "labels_used_only_for_post_selection_diagnosis": True,
              "no_generalization_or_model_accuracy_claim": True,
              "input_sha256": input_hashes, "diagnostic_source_sha256": digest(Path(__file__)),
              "frozen_dependency_hashes_verified": len(protocol["source_hashes"]),
              "summary": summary,
              "interpretation": [
                  "On these cases, required condition/value links and their byte feasibility are already correct; do not infer generic dependency extraction correctness.",
                  "Missing required groups all retain positive gain. The failure is in ranking/greedy budget allocation, not a zero-score stop or intrinsic byte shortage.",
                  "One global word-coverage counter discounts repeated evidence terms across distinct query items; this does not encode which requested item has been covered.",
                  "A union of multiple item descriptors permits cross-item attribute combinations. Inspect the selected non-target source and query item texts before claiming conjunction preservation.",
                  "Numbered-list digits and generic answer instructions are currently eligible query terms; public-text matching should be audited independently from evidence preservation.",
                  "This replay establishes behavior of the old policy, not a causal performance claim or a result for any proposed replacement."
              ], "cases": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"output": str(output), "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    diagnose(parser.parse_args().output)
