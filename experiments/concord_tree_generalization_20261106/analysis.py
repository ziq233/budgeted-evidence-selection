"""Post-hoc analysis of a frozen offline run; no model calls or selection edits.

The outcome is designated reference-evidence completeness, not answer accuracy.
Four snapshots are repeated observations of a base case. Layout/structure pairs
also share six domain/seed worlds, so no row-level significance claim is made.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


TREE = "tree_path_closure"
COMPARATORS = ("flat_bm25", "source_bundle", "whole_source", "flat_path_rank", "flat_path_closure")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def node_render(node):
    return (f"[id={node['id']} source={node['source']} parent={node['parent'] or '-'} "
            f"refs={','.join(node['refs']) or '-'}]\n{node['text']}\n\n")


def group_counts(rows, dimensions):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in dimensions)].append(row)
    result = []
    for key, values in sorted(groups.items()):
        feasible = [row for row in values if row["reference_evidence_fits"]]
        result.append({**dict(zip(dimensions, key)), "snapshot_count": len(values),
                       "base_cases": len({row["case_id"] for row in values}),
                       "reference_complete": sum(row["all_required"] for row in values),
                       "reference_fits": len(feasible),
                       "complete_when_reference_fits": sum(row["all_required"] for row in feasible)})
    return result


def comparison(rows, budget, comparator, subset):
    selected = [row for row in rows if row["budget"] == budget and subset(row)]
    by_key = {(row["case_id"], row["state"], row["mode"]): row for row in selected}
    tree = [row for row in selected if row["mode"] == TREE]
    outcomes, clusters, worlds = [], defaultdict(list), defaultdict(list)
    for row in tree:
        other = by_key[row["case_id"], row["state"], comparator]
        difference = int(row["all_required"]) - int(other["all_required"])
        item = {"case_id": row["case_id"], "state": row["state"],
                "tree_complete": row["all_required"], "other_complete": other["all_required"],
                "difference": difference}
        outcomes.append(item)
        clusters[row["case_id"]].append(item)
        worlds[(row["domain"], row["seed"])].append(item)
    cluster_rows = [{"case_id": key, "snapshots": len(values),
                     "tree_complete_states": sum(value["tree_complete"] for value in values),
                     "other_complete_states": sum(value["other_complete"] for value in values),
                     "difference": sum(value["difference"] for value in values),
                     "mean_difference": sum(value["difference"] for value in values) / len(values)}
                    for key, values in sorted(clusters.items())]
    world_rows = [{"domain": key[0], "seed": key[1], "snapshots": len(values),
                   "difference": sum(value["difference"] for value in values),
                   "mean_difference": sum(value["difference"] for value in values) / len(values)}
                  for key, values in sorted(worlds.items())]
    return {"budget": budget, "comparator": comparator,
            "snapshot_count": len(outcomes), "base_cases": len(clusters), "domain_seed_worlds": len(worlds),
            "tree_complete": sum(value["tree_complete"] for value in outcomes),
            "other_complete": sum(value["other_complete"] for value in outcomes),
            "snapshot_wins": sum(value["difference"] > 0 for value in outcomes),
            "snapshot_losses": sum(value["difference"] < 0 for value in outcomes),
            "both_complete": sum(value["tree_complete"] and value["other_complete"] for value in outcomes),
            "both_incomplete": sum(not value["tree_complete"] and not value["other_complete"] for value in outcomes),
            "base_cluster_wins": sum(value["difference"] > 0 for value in cluster_rows),
            "base_cluster_losses": sum(value["difference"] < 0 for value in cluster_rows),
            "base_cluster_ties": sum(value["difference"] == 0 for value in cluster_rows),
            "tree_complete_on_every_state_cases": sum(value["tree_complete_states"] == value["snapshots"] for value in cluster_rows),
            "other_complete_on_every_state_cases": sum(value["other_complete_states"] == value["snapshots"] for value in cluster_rows),
            "base_cluster_rows": cluster_rows, "domain_seed_world_rows": world_rows,
            "discordant_snapshots": [value for value in outcomes if value["difference"]]}


def example(case_id, budget, fixtures, prepared, narrative):
    state = "initial"
    case = fixtures[case_id]
    public = case["snapshots"][state]
    node_map = {node["id"]: node for node in public["nodes"]}
    record = prepared[case_id, state, budget]
    required = set(record["evaluator"]["required_ids"])
    costs = {key: len(node_render(node).encode()) for key, node in node_map.items()}
    modes = {}
    for mode in (TREE, "source_bundle", "flat_bm25"):
        projection = record["modes"][mode]
        chosen = set(projection["selected_ids"])
        trace = []
        for step, item in enumerate(projection["trace"], 1):
            trace.append({**item, "step": step, "anchor_text": node_map[item["anchor"]]["text"],
                          "added_nodes": [{**node_map[key], "bytes": costs[key],
                                           "specified_reference": key in required} for key in item["added"]]})
        modes[mode] = {"charged_bytes": projection["charged_bytes"], "remaining_bytes": budget-projection["charged_bytes"],
                       "reference_complete": required <= chosen,
                       "selected_reference_bytes": sum(costs[key] for key in chosen & required),
                       "selected_other_bytes": sum(costs[key] for key in chosen-required),
                       "selected_container_bytes": sum(costs[key] for key in chosen if "container." in node_map[key]["text"]),
                       "selected_administrative_note_bytes": sum(costs[key] for key in chosen if " note." in node_map[key]["text"]),
                       "missing_nodes": [{**node_map[key], "bytes": costs[key]} for key in sorted(required-chosen)],
                       "trace": trace}
    return {"case_id": case_id, "state": state, "budget": budget,
            "question": public["question"], "expected_answers": record["evaluator"]["answers"],
            "specified_reference_bytes": sum(costs[key] for key in required),
            "interpretation": narrative, "modes": modes}


def closure_feasibility(fixtures, prepared_list):
    observations = []
    for record in prepared_list:
        case = fixtures[record["case_id"]]
        public = case["snapshots"][record["state"]]
        nodes = {node["id"]: node for node in public["nodes"]}
        required = set(record["evaluator"]["required_ids"])
        closure = set()
        for node_id in required:
            while node_id is not None:
                closure.add(node_id)
                node_id = nodes[node_id]["parent"]
        raw_cost = sum(len(node_render(nodes[key]).encode()) for key in required)
        closed_cost = sum(len(node_render(nodes[key]).encode()) for key in closure)
        complete = required <= set(record["modes"][TREE]["selected_ids"])
        budget = record["budget"]
        category = ("complete" if complete else "reference_itself_exceeds_budget" if raw_cost > budget
                    else "only_full_ancestor_closure_exceeds_budget" if closed_cost > budget
                    else "incomplete_despite_affordable_full_closure")
        observations.append({"case_id": record["case_id"], "state": record["state"],
                             "budget": budget, "domain": case["domain"], "layout": case["layout"],
                             "structure": case["structure"], "reference_bytes": raw_cost,
                             "ancestor_closure_bytes": closed_cost, "outcome": category})
    summary = []
    for budget in (1200, 2400, 4800):
        subset = [row for row in observations if row["budget"] == budget]
        categories = sorted({row["outcome"] for row in subset})
        summary.append({"budget": budget, "snapshots": len(subset),
                        "full_reference_closure_fits": sum(row["ancestor_closure_bytes"] <= budget for row in subset),
                        "counts": {key: sum(row["outcome"] == key for row in subset) for key in categories}})
    return {"summary": summary, "observations": observations,
            "interpretation": "A reference set can fit while the policy-required ancestor closure does not. Allocation/ranking changes alone cannot overcome that policy-level budget obstruction."}


def analyze(run):
    fixture_list = read(run/"fixtures.json")
    fixtures = {case["id"]: case for case in fixture_list}
    prepared_list = read(run/"prepared.json")
    prepared = {(record["case_id"], record["state"], record["budget"]): record for record in prepared_list}
    rows = read(run/"rows.json")
    if len(fixtures) != 36 or len(prepared) != 432 or len(rows) != 3024:
        raise ValueError("Unexpected frozen run dimensions")
    for row in rows:
        record = prepared[row["case_id"], row["state"], row["budget"]]
        projection = record["modes"][row["mode"]]
        selected, required = set(projection["selected_ids"]), set(record["evaluator"]["required_ids"])
        public = fixtures[row["case_id"]]["snapshots"][row["state"]]
        rendered = "".join(node_render(node) for node in public["nodes"] if node["id"] in selected)
        if (rendered != projection["rendered"] or len(rendered.encode()) != row["charged_bytes"]
                or row["all_required"] != (required <= selected)
                or sorted(row["missing_ids"]) != sorted(required-selected)
                or row["required_retained"] != len(required & selected)):
            raise AssertionError("Saved row, reference labels and projection disagree")
    equivalence = all(record["modes"][TREE]["selected_ids"] == record["modes"]["flat_path_closure"]["selected_ids"]
                      and record["modes"][TREE]["rendered"] == record["modes"]["flat_path_closure"]["rendered"]
                      for record in prepared_list)
    key_modes = ("flat_bm25", "source_bundle", TREE, "whole_source")
    key_rows = [row for row in rows if row["mode"] in key_modes]
    live_filter = lambda row: row["structure"] == "local_sparse" and row["state"] in ("initial", "parent_changed")
    result = {
        "scope": "Post-hoc frozen offline evidence analysis; no API, no algorithm/fixture changes, no unique-proof or model-accuracy claim.",
        "input_sha256": {name: digest(run/name) for name in ("fixtures.json", "prepared.json", "rows.json", "protocol.json")},
        "verified_saved_rows": len(rows), "tree_flat_closure_equivalent_on_all_projections": equivalence,
        "sampling_units": {"snapshots": 144, "base_cases": 36, "domain_seed_worlds": 6,
                           "note": "Four states share one base case; layout and structure variants share domain/seed facts. Counts are descriptive, not 144 independent samples."},
        "by_domain": group_counts(key_rows, ("budget", "domain", "mode")),
        "by_structure": group_counts(key_rows, ("budget", "structure", "mode")),
        "by_layout": group_counts(key_rows, ("budget", "layout", "mode")),
        "reference_vs_full_ancestor_closure_feasibility": closure_feasibility(fixtures, prepared_list),
        "paired": [comparison(rows, budget, mode, lambda row: True)
                   for budget in (1200, 2400, 4800) for mode in COMPARATORS],
        "declared_live_subset_evidence_only": [comparison(rows, 2400, mode, live_filter) for mode in COMPARATORS],
        "examples": [
            example("generalization-policy-local_sparse-concentrated-s41", 2400, fixtures, prepared,
                    "Two wrong but lexically attractive complete leaves are admitted first with uninformative ancestors. Their 1813 bytes leave 587; the correct 461-byte leaf also needs a 159-byte container under the closure policy, so its 620-byte unit is skipped. A 380-byte administrative path is then admitted. This is ranking plus closure cost, not an unavailable reference fact."),
            example("generalization-software-local_dense-concentrated-s41", 4800, fixtures, prepared,
                    "All eight requested reference leaves cost 2828 bytes, but their full ancestor closure costs 5014 and cannot fit 4800. Seven retained leaves use 2474, empty containers use 2027 and one note uses 210. The eighth 354-byte leaf is lost because its conservative path also needs a container. The flat and source methods retain all references."),
            example("generalization-software-cross_source-ancestor_separated-s41", 4800, fixtures, prepared,
                    "The first selected anchor is the correct service and explicitly names its external value node. Parent closure never follows that reference. Subsequent related paths and repeated administrative notes consume the budget while the linked retry value remains absent. This is a disclosed reference-navigation boundary, not evidence that all tree or graph methods fail."),
        ],
        "next_hypotheses": [
            "Separate query demands before global allocation so one demand or source cannot consume the whole budget; apply the same decomposition to every comparator.",
            "Rank complete evidence units by marginal demand coverage and marginal charged bytes, with shared ancestors charged once. Test budget curves rather than a single fitted threshold.",
            "Distinguish operative qualifiers from empty containers using public semantics or an explicit authoring contract; any semantic classifier has its own errors and cost. Do not silently drop arbitrary parents.",
            "Treat explicit cross-source links separately from ancestry and account for referenced evidence cost. Keep this negative boundary in the current frozen report.",
            "Retain a relational implementation with identical closure as an equivalence control; token improvements establish a selection policy, not a uniquely tree-based storage benefit.",
        ],
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run)
    with args.output.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps({"verified_rows": result["verified_saved_rows"],
                      "base_cases": 36, "worlds": 6, "output": str(args.output)}))
