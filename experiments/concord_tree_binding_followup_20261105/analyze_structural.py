"""Read-only audit/analysis of a frozen structural screen; no rerun or model.

Writes one new analysis.json exclusively. Reconstructs the two item policies'
rendered messages from recorded selections, not from a new selector run.
Frozen reference-set completeness is kept unchanged and is distinguished
from proof that every labelled block is semantically indispensable.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path


FACTORS = ("operation", "structure", "reference", "descriptor_placement")
FLAT, ROUTED = "item_flat_bundle", "item_routed_bundle"


def read(path):
    return json.loads(path.read_text())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guide_from_snapshot(folder):
    path = folder/"code_snapshot/experiments/concord_demand/projection.py"
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "GUIDE" for t in statement.targets):
            value = ast.literal_eval(statement.value)
            if not isinstance(value, str):
                raise ValueError("Frozen GUIDE is not a string")
            return value
    raise ValueError("Frozen render GUIDE not found")


def rendered(record, mode, guide):
    stats = record["modes"][mode]["statistics"]
    omitted = set(map(tuple, stats["omitted_positions"]))
    messages = copy.deepcopy(record["stock"])
    for index, parts in record["parts"].items():
        i = int(index)
        hidden = [part for j, part in enumerate(parts) if (i, j) in omitted]
        if hidden:
            sources = sorted({source for part in hidden for source, _ in part["scope"]["sources"]})
            messages[i]["content"] = "".join(part["text"] for j, part in enumerate(parts) if (i, j) not in omitted)
            messages[i]["content"] += "\n[Not loaded from: " + "; ".join(sources) + "]\n"
    if omitted:
        messages[0]["content"] += guide
    navigation = stats["navigation"]
    messages[navigation["inventory_index"]]["content"] = navigation["content"]
    return messages


def aggregate_rows(rows):
    result = {"n": len(rows), "reference_complete": sum(r["all_required"] for r in rows),
              "feasible_reference_sets": sum(r["reference_feasible"] for r in rows),
              "complete_when_feasible": sum(r["all_required"] and r["reference_feasible"] for r in rows),
              "required_kept": sum(r["required_kept"] for r in rows),
              "required_count": sum(r["required_count"] for r in rows),
              "mean_body_bytes": sum(r["body_bytes"] for r in rows)/len(rows),
              "mean_charged_bytes": sum(r["charged_bytes"] for r in rows)/len(rows)}
    return result


def aggregate_pairs(pairs):
    return {"n": len(pairs), "feasible_reference_sets": sum(p["reference_feasible"] for p in pairs),
            "routed_complete_wins": sum(p["complete_outcome"] == "routed_win" for p in pairs),
            "flat_complete_wins": sum(p["complete_outcome"] == "flat_win" for p in pairs),
            "both_complete": sum(p["complete_outcome"] == "both_complete" for p in pairs),
            "both_incomplete": sum(p["complete_outcome"] == "both_incomplete" for p in pairs),
            "identical_rendered_inputs": sum(p["input_equal"] for p in pairs),
            "different_rendered_inputs": sum(not p["input_equal"] for p in pairs),
            "routed_more_required_blocks": sum(p["required_kept_delta"] > 0 for p in pairs),
            "flat_more_required_blocks": sum(p["required_kept_delta"] < 0 for p in pairs),
            "net_required_kept_delta": sum(p["required_kept_delta"] for p in pairs),
            "routed_mean_added_body_bytes": sum(p["body_bytes_delta"] for p in pairs)/len(pairs)}


def grouped(values, keys, aggregate):
    buckets = defaultdict(list)
    for value in values:
        group = tuple(value[k] if k in value else value["factors"][k] for k in keys)
        buckets[group].append(value)
    return [{**dict(zip(keys, key)), **aggregate(v)} for key, v in sorted(buckets.items())]


def run(folder):
    if (folder/"analysis.json").exists():
        raise FileExistsError("analysis.json already exists; refusing overwrite")
    protocol = read(folder/"protocol.json")
    fixtures = read(folder/"fixtures.json")
    rows = read(folder/"rows.json")
    prepared = read(folder/"prepared.json")
    if sha(folder/"fixtures.json") != protocol["fixtures_sha256"]:
        raise ValueError("Frozen fixture digest mismatch")
    for name, digest in protocol["source_hashes"].items():
        if sha(folder/"code_snapshot"/name) != digest:
            raise ValueError("Frozen source snapshot mismatch: " + name)
    cases = {c["id"]: c for c in fixtures}
    by_row = {(r["case"], r["budget"], r["mode"]): r for r in rows}
    if len(cases) != 108 or len(prepared) != 324 or len(by_row) != len(rows) or len(rows) != 1944:
        raise ValueError("Unexpected or duplicate structural design")
    guide = guide_from_snapshot(folder)
    pairs, enriched, semantic_notes = [], [], []
    for record in prepared:
        case, budget = record["case"], record["budget"]
        if case != cases[case["id"]]:
            raise ValueError("Prepared case differs from fixture")
        required = set(case["evaluator"]["evidence_ids"])
        positions = {tuple(p["position"]): p["id"] for p in record["positions"]}
        texts = {positions[int(i), j]: part["text"]
                 for i, parts in record["parts"].items() for j, part in enumerate(parts)
                 if (int(i), j) in positions}
        by_id = {b["id"]: b for b in case["blocks"]}
        if any(texts[bid] != by_id[bid]["text"] for bid in texts):
            raise ValueError("Frozen raw observations differ from fixture evidence")
        required_bytes = sum(len(texts[bid].encode()) for bid in required)
        navs = {s["statistics"]["navigation_bytes"] for mode, s in record["modes"].items() if mode != "stock"}
        if len(navs) != 1:
            raise ValueError("Pruned arms have unequal navigation cost")
        navigation_bytes = navs.pop()
        feasible = required_bytes + navigation_bytes <= budget
        for mode, saved in record["modes"].items():
            stats = saved["statistics"]
            kept = {positions[tuple(p)] for p in stats["kept_positions"]}
            row = by_row[case["id"], budget, mode]
            body_bytes = sum(len(texts[bid].encode()) for bid in kept)
            if (kept != set(row["kept_ids"]) or required-kept != set(row["missing_ids"]) or
                    row["all_required"] != (required <= kept) or row["required_kept"] != len(required & kept) or
                    row["required_count"] != len(required) or body_bytes != row["body_bytes"] or
                    row["charged_bytes"] != body_bytes+stats["navigation_bytes"]):
                raise ValueError("Recorded coverage or byte audit mismatch")
            if mode != "stock" and row["charged_bytes"] > budget:
                raise ValueError("Pruned arm exceeds common budget")
            enriched.append({**row, "required_raw_bytes": required_bytes,
                             "shared_navigation_bytes": navigation_bytes,
                             "reference_feasible": feasible})
        flat = by_row[case["id"], budget, FLAT]
        routed = by_row[case["id"], budget, ROUTED]
        if flat["all_required"] and routed["all_required"]:
            outcome = "both_complete"
        elif routed["all_required"]:
            outcome = "routed_win"
        elif flat["all_required"]:
            outcome = "flat_win"
        else:
            outcome = "both_incomplete"
        flat_input, routed_input = rendered(record, FLAT, guide), rendered(record, ROUTED, guide)
        pairs.append({"case": case["id"], "budget": budget, "factors": case["factors"],
                      "reference_feasible": feasible, "required_raw_bytes": required_bytes,
                      "shared_navigation_bytes": navigation_bytes, "complete_outcome": outcome,
                      "input_equal": flat_input == routed_input,
                      "flat_input_sha256": hashlib.sha256(canonical(flat_input)).hexdigest(),
                      "routed_input_sha256": hashlib.sha256(canonical(routed_input)).hexdigest(),
                      "required_kept_delta": routed["required_kept"]-flat["required_kept"],
                      "body_bytes_delta": routed["body_bytes"]-flat["body_bytes"],
                      "flat_missing": flat["missing_ids"], "routed_missing": routed["missing_ids"],
                      "flat_trace": record["modes"][FLAT]["statistics"]["item_trace"],
                      "routed_trace": record["modes"][ROUTED]["statistics"]["item_trace"]})
    for case in fixtures:
        f, ev = case["factors"], case["evaluator"]
        if f["operation"] == "maximum" and "Report all selected values" not in case["question"]:
            raise ValueError("Maximum task does not require all selected values")
        if f["operation"] == "direct_low":
            expected_conditions = f["reference"] == "descriptive" or f["structure"] == "cross_source_sparse"
            if bool(ev["decision_ids"]) != expected_conditions:
                raise ValueError("Unexpected direct-lookup condition labels")
            if f["structure"] == "cross_source_sparse":
                semantic_notes.append({"case": case["id"], "issue": "potential_alternative_binding_inference",
                    "explanation": "Condition carries the explicit cross-source allocation reference, but entry identifiers share a numeric suffix with the original source path. A model may infer the association without retaining that explicit link. Frozen labels are a specified reference proof set, not proof of unique semantic minimality."})
    result = {
        "status": "passed_readonly_analysis", "provider_requests": 0,
        "input_sha256": {name: sha(folder/name) for name in ("protocol.json", "fixtures.json", "rows.json", "prepared.json", "summary.json")},
        "analysis_script_sha256": sha(Path(__file__)), "cases": len(fixtures), "budget_cases": len(prepared),
        "row_checks": len(rows), "frozen_source_files_verified": len(protocol["source_hashes"]),
        "metric_scope": "Frozen specified-reference evidence completeness, not answer accuracy, semantic-minimal evidence, provider tokens, or runtime savings.",
        "affordability_scope": "Sum of original full-block UTF8 bytes for evaluator.evidence_ids plus the identical added navigation charge. Stock is unconstrained and must not be judged by the pruning budget.",
        "input_comparison_scope": "Independently reconstruct item_flat and item_routed messages from frozen stock, recorded omissions, frozen GUIDE and recorded directory; no selector or model is rerun.",
        "by_budget_mode": grouped(enriched, ("budget", "mode"), aggregate_rows),
        "by_factor_mode": {factor: grouped(enriched, ("budget", factor, "mode"), aggregate_rows) for factor in FACTORS},
        "by_all_factors_mode": grouped(enriched, ("budget",)+FACTORS+("mode",), aggregate_rows),
        "paired_by_budget": grouped(pairs, ("budget",), aggregate_pairs),
        "paired_by_factor": {factor: grouped(pairs, ("budget", factor), aggregate_pairs) for factor in FACTORS},
        "paired_by_all_factors": grouped(pairs, ("budget",)+FACTORS, aggregate_pairs),
        "pairs": pairs, "label_audit": {
            "maximum": "All 36 maximum cases explicitly require every selected value, so maximum-only shortcut proofs do not satisfy the declared answer contract.",
            "direct_local_named_or_alias": "Conditions are not labelled required; direct value plus common identity directory suffices.",
            "direct_descriptive": "Condition carries applicability fields; split descriptor cases additionally require header body. Directory contains only title/alias identity metadata.",
            "cross_direct_potential_nonminimal_cases": semantic_notes,
            "general_caveat": "Coverage checks one predeclared sufficient reference set. Alternative logical proofs, source elimination or identifier inference have not been exhaustively ruled out. Do not interpret a missing labelled block as a proved wrong model answer."},
    }
    with (folder/"analysis.json").open("xb") as handle:
        handle.write(canonical(result)+b"\n")
    print(json.dumps({"status": result["status"], "paired_by_budget": result["paired_by_budget"],
                      "label_caveat_cases": len(semantic_notes)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    run(parser.parse_args().run)
