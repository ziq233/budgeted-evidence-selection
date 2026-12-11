"""Independent checked-reader ledger replay, without importing live clients.

This verifies frozen inputs, exact wire payloads, structured answers, citations,
strict declared scoring, executed reads and all reported usage. Semantic gold
adjudication remains a separate audit. Nothing here repairs an answer or calls
an API. The bounded check text is preserved, never interpreted or rewarded.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path
import random

from experiments.concord_tree_generalization_20261106 import audit_fixed as fixed
from experiments.concord_tree_generalization_20261106 import audit_live as core
from .audit import independent_view


ROOT = core.ROOT
ARMS = ("full", "source_bundle", "tree_path_closure", "demand_path_witness_refs", "branch_rank_refs", "branch_title_refs")
STATES = ("initial", "parent_changed")
STRUCTURES = ("local_sparse", "cross_source")
NUMERIC = " For every numeric answer, value must contain only the number (digits and any required sign or decimal point), with no unit or explanation; nonnumeric answers must use the literal value requested by the question."
GATE = " This is a one-response reader diagnostic. No read_source result will be supplied; answer using the visible observations."
CONTRACTS = {"branch-checked-reader-two-repeats-v1": NUMERIC}
SCHEMA_CONTRACT = "public-answer-object-checked-v1"
CHECK = " For each key, write check before value: give a concise, verifiable summary of the supplied facts and applicable rule, with the explicit calculation or comparison and its result; check must be a nonempty string of at most 800 characters."
CHECK_POLICY = "Required nonblank bounded verification text; never interpreted, executed, repaired or rewarded. Original value and evidence scoring remain unchanged."


def checked_schema(question):
    schema = copy.deepcopy(fixed.schema_for(question, "public-answer-object-v2"))
    for item in schema["properties"]["answers"]["properties"].values():
        item["properties"] = {"check": {"type": "string", "minLength": 1, "maxLength": 800}, **item["properties"]}
        item["required"] = ["check", "value", "evidence_ids"]
    return schema


def checked_system(calls, kind):
    system = fixed.system_prompt(calls)
    old = "Each key maps to {value, evidence_ids}."
    if system.count(old) != 1:
        raise ValueError("Independent base system interface changed")
    return system.replace(old, "Each key maps to {check, value, evidence_ids}.") + NUMERIC + (GATE if kind == "gate" else "") + CHECK


def inspect_checked_call(folder, messages, entry, seen, protocol, totals, checks):
    value, measured, error = fixed.inspect_call(folder, messages, entry, seen, protocol, totals, checks)
    if error is None and value["action"] == "answer":
        if any(not item["check"].strip() for item in value["answers"].values()):
            return None, measured, "business_contract_failure:ValueError"
    return value, measured, error


def verify_inputs(run, protocol, entries, checks):
    kind, contract = protocol["kind"], protocol["contract"]
    checks.true(kind in ("gate", "pilot") and contract in CONTRACTS, "known explicit protocol")
    checks.equal(protocol["schema_contract"], SCHEMA_CONTRACT, "explicit checked fixed-key schema")
    checks.equal(protocol["check_policy"], CHECK_POLICY, "bounded check never executed or rewarded")
    checks.true(protocol["no_retry"] is True and protocol["no_text_repair"] is True and protocol["enable_thinking"] is False, "no retries/repair/thinking")
    arms = ["oracle_reference"] if kind == "gate" else list(ARMS)
    calls, guard = (1, 150000) if kind == "gate" else (3, 1400000)
    seeds = [2026110700] if kind == "gate" else [2026110701, 2026110702]
    checks.equal((protocol["repeats"], protocol["repeat_seeds"]), (len(seeds), seeds), "fixed complete repeats")
    checks.equal((protocol["arms"], protocol["max_calls"], protocol["budget_guard"], protocol["max_requests"], len(protocol["trials"])),
                 (arms, calls, guard, 32 * len(arms) * calls * len(seeds), 32 * len(arms) * len(seeds)), "frozen factor design and request limits")
    checks.equal(protocol["selection"], {"seed": 71, "budget": 2400, "structures": list(STRUCTURES), "states": list(STATES), "rule": "Complete declared factor grid; no result filtering."}, "public selection declaration")
    checks.equal(protocol["predeclared_pilot_arms"], list(ARMS), "predeclared pilot arms")
    sources = [Path(name).parent for name in protocol["upstream_files"] if Path(name).name == "protocol.json"
               and core.read(name).get("cohort") == "holdout" and core.read(name).get("live_arms") == list(ARMS)
               and core.read(name).get("live_repeats") == 2]
    checks.equal(len(sources), 1, "one frozen holdout predecessor")
    if len(sources) != 1:
        raise ValueError("Ambiguous holdout provenance")
    offline = sources[0]
    offline_protocol = core.read(offline / "protocol.json")
    checks.equal(offline_protocol["live_arms"], list(ARMS), "offline-declared pilot arms")
    checks.equal(offline_protocol["live_budget"], 2400, "offline-declared evidence budget")
    offline_rows = [row for row in core.read(offline / "prepared.json") if row["seed"] == 71 and row["budget"] == 2400
                    and row["state"] in STATES and row["structure"] in STRUCTURES]
    selected = {(row["case_id"], row["state"]): row for row in offline_rows}
    domains, layouts = sorted({row["domain"] for row in offline_rows}), sorted({row["layout"] for row in offline_rows})
    checks.equal((len(domains), len(layouts), len(offline_rows), len(selected), len(entries)), (4, 2, 32, 32, 32), "complete factor counts")
    checks.equal({(row["domain"], row["layout"], row["structure"], row["state"]) for row in offline_rows},
                 set(itertools.product(domains, layouts, STRUCTURES, STATES)), "complete factor product")
    checks.equal({(entry["case_id"], entry["state"]) for entry in entries.values()}, set(selected), "no result-based case filtering")
    checks.equal(list(entries), sorted(entries), "sorted prepared entry order")
    checks.equal(set(protocol["entry_schema_sha256"]), set(entries), "complete schema registry")
    fixtures = {case["id"]: case for case in core.read(offline / "fixtures.json")}
    freshness = {(row["case_id"], row["state"]): row for row in core.read(offline / "freshness.json")}
    documents = 0
    for entry_id, entry in entries.items():
        checks.equal(entry_id, entry["case_id"] + "--" + entry["state"], "entry ID")
        previous = selected[entry["case_id"], entry["state"]]
        for key in ("case_id", "state", "domain", "layout", "structure", "seed", "budget", "public", "evaluator"):
            checks.equal(entry[key], previous[key], entry_id + ": predecessor " + key)
        public = entry["public"]
        original = fixtures[entry["case_id"]]["snapshots"][entry["state"]]
        checks.equal(public, independent_view(original), entry_id + ": common natural presentation")
        checks.equal(set(public), {"question", "nodes"}, entry_id + ": public input fields")
        for node in public["nodes"]:
            checks.equal(set(node), {"id", "parent", "source", "text", "refs"}, entry_id + ": no hidden node labels")
        keys = fixed.public_keys(public["question"])
        checks.equal(entry["answer_keys"], keys, entry_id + ": public answer keys")
        checks.equal(entry["schema"], checked_schema(public["question"]), entry_id + ": independent schema")
        checks.equal(core.digest(core.canonical(entry["schema"])), protocol["entry_schema_sha256"][entry_id], entry_id + ": schema digest")
        checks.equal(entry["sources"], core.public_sources(public), entry_id + ": source text and ordering")
        checks.equal(set(entry["modes"]), set(arms), entry_id + ": arm set")
        ids = [node["id"] for node in public["nodes"]]
        checks.equal(len(ids), len(set(ids)), entry_id + ": unique nodes")
        required = set(entry["evaluator"]["required_ids"])
        checks.true(required and required <= set(ids), entry_id + ": valid reference labels")
        directory = "\n".join(sorted(entry["sources"]))
        for arm in arms:
            choice = entry["modes"][arm]
            selection = choice["selection"]
            if kind == "gate":
                kept = [identifier for identifier in ids if identifier in required]
                raw = core.render(public, kept)
                checks.equal(selection, {"selected_ids": kept, "rendered": raw, "charged_bytes": len(raw.encode()),
                                         "mode": "oracle_reference", "reference_labelled_diagnostic_only": True}, entry_id + ": labelled diagnostic only")
            else:
                checks.equal(selection, previous["modes"][arm], entry_id + ": frozen algorithm selection " + arm)
                checks.true(arm == "full" or selection["charged_bytes"] <= 2400, entry_id + ": selection budget")
            raw = core.render(public, selection["selected_ids"])
            checks.equal(selection["rendered"], raw, entry_id + ": original evidence text")
            checks.equal(selection["charged_bytes"], len(raw.encode()), entry_id + ": evidence UTF8 bytes")
            system = checked_system(calls, kind)
            user = "Available source paths (data):\n" + directory + "\nVisible current observations (data):\n" + raw + "\nQuestion:\n" + public["question"]
            checks.equal(choice["messages"], [{"role": "system", "content": system}, {"role": "user", "content": user}], entry_id + ": public-only messages " + arm)
        trace = freshness[entry["case_id"], entry["state"]]
        checks.equal(trace["shown_sha256"], core.digest(core.canonical(public)), entry_id + ": current shown hash")
        checks.equal(trace["refreshed_sha256"], core.digest(core.canonical(original)), entry_id + ": actual refresh hash")
        checks.equal({row["source"] for row in trace["trace"]}, set(entry["sources"]), entry_id + ": complete fresh sources")
        for source in trace["trace"]:
            path = offline / "workspaces" / entry["case_id"] / entry["state"] / source["source"]
            before = offline / "workspaces" / entry["case_id"] / "initial" / source["source"]
            checks.equal(source["version"], core.sha(path), entry_id + ": actual current source version")
            checks.equal(source["content_sha256"], core.sha(path), entry_id + ": actual current content")
            checks.equal(source["before"]["version"], core.sha(before), entry_id + ": actual initial version")
            checks.equal(source["before"]["content_sha256"], core.sha(before), entry_id + ": actual initial content")
            checks.equal(source["changed"], core.sha(path) != core.sha(before), entry_id + ": source change flag")
            checks.equal(core.read(path), [node for node in original["nodes"] if node["source"] == source["source"]], entry_id + ": raw source values")
            documents += 1
    trials = []
    for repeat, seed in enumerate(seeds, 1):
        rng = random.Random(seed)
        identifiers = sorted(entries)
        rng.shuffle(identifiers)
        for identifier in identifiers:
            ordered_arms = list(arms)
            rng.shuffle(ordered_arms)
            trials.extend({"id": identifier + "--" + arm + "--r" + str(repeat), "entry": identifier, "mode": arm, "repeat": repeat} for arm in ordered_arms)
    checks.equal(protocol["trials"], trials, "frozen independently shuffled complete repeat order")
    return {"offline_cases_checked": len(entries), "fresh_source_documents_checked": documents, "offline_run": str(offline)}


def replay(folder, trial, entry, protocol, totals, checks):
    choice = entry["modes"][trial["mode"]]
    messages = copy.deepcopy(choice["messages"])
    seen = set(choice["selection"]["selected_ids"])
    usage = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")}
    reads, unexecuted, answer, error = [], [], None, None
    calls = sorted(folder.glob("call-*"), key=lambda path: int(path.name.split("-")[-1]))
    checks.equal([path.name for path in calls], [f"call-{i}" for i in range(1, len(calls) + 1)], str(folder) + ": contiguous calls")
    checks.true(len(calls) <= protocol["max_calls"], str(folder) + ": max calls")
    byte_costs = {"serialized_request_utf8_bytes": 0, "serialized_response_utf8_bytes": 0, "executed_read_result_utf8_bytes": 0}
    for call in calls:
        checks.true(error is None and answer is None and not unexecuted, str(call) + ": no retry after terminal result")
        previous_used = totals["total_tokens"]
        value, measured, call_error = inspect_checked_call(call, messages, entry, seen, protocol, totals, checks)
        if (call / "requests.jsonl").exists():
            request = core.one(call / "requests.jsonl", checks)
            byte_costs["serialized_request_utf8_bytes"] += request["serialized_bytes"]
            checks.true(previous_used + request["serialized_bytes"] + 16384 <= protocol["budget_guard"], str(call) + ": frozen pre-request cost guard")
        if (call / "responses.jsonl").exists():
            byte_costs["serialized_response_utf8_bytes"] += core.one(call / "responses.jsonl", checks)["raw_response_bytes"]
        if measured is not None:
            for key, amount in measured.items():
                usage[key] += amount
        if call_error is not None:
            error = call_error
            continue
        messages.append({"role": "assistant", "content": core.canonical(value).decode()})
        if value["action"] == "answer":
            answer = value
        elif protocol["kind"] == "gate":
            unexecuted.append(value["path"])
        else:
            reads.append(value["path"])
            source = entry["sources"][value["path"]]
            seen.update(source["ids"])
            byte_costs["executed_read_result_utf8_bytes"] += len(source["text"].encode())
            messages.append({"role": "user", "content": "read_source result (data):\n" + source["text"]})
    if not (folder / "metrics.json").exists():
        checks.true(error is not None or not calls, str(folder) + ": explicit stopped call failure")
        return None, {"trial": trial["id"], "failure_kind": error, "known_usage": usage, "observed_calls": len(calls)}, byte_costs
    checks.equal(error, None, str(folder) + ": completed protocol validity")
    checks.true(answer is not None or len(calls) == protocol["max_calls"], str(folder) + ": answer or call limit")
    first = core.one(folder / "call-1" / "requests.jsonl", checks)
    initial = {"initial_payload_sha256": core.digest(core.canonical(first["payload"])),
               "initial_schema_sha256": core.digest(core.canonical(first["payload"]["response_format"]["json_schema"]["schema"])),
               "initial_messages_sha256": core.digest(core.canonical(first["payload"]["messages"]))}
    metric = {**trial, **usage, **fixed.grade(answer, entry["evaluator"], seen), **initial,
              **{key: entry[key] for key in ("case_id", "state", "domain", "layout", "structure", "seed")},
              "requests": len(calls), "read_sources": reads, "unexecuted_read_sources": unexecuted,
              "visible_ids": sorted(seen), "incomplete": answer is None, "result": answer}
    checks.equal(core.read(folder / "metrics.json"), metric, str(folder) + ": independent metric/strict scoring")
    checks.equal(core.read(folder / "final-messages.json"), messages, str(folder) + ": exact conversation including every read")
    return metric, None, byte_costs


def metric_index(metrics, checks):
    index = {(row["entry"], row["mode"], row["repeat"]): row for row in metrics}
    checks.equal(len(index), len(metrics), "unique case/arm/repeat metrics, never overwrite a repeat")
    return index


def independent_paired(metrics, arms, checks):
    index = metric_index(metrics, checks)
    result = []
    for entry, repeat in sorted({(row["entry"], row["repeat"]) for row in metrics}):
        for baseline, candidate in itertools.combinations(arms, 2):
            if (entry, baseline, repeat) not in index or (entry, candidate, repeat) not in index:
                continue
            left, right = index[entry, baseline, repeat], index[entry, candidate, repeat]
            result.append({"entry": entry, "repeat": repeat, "baseline": baseline, "candidate": candidate,
                           "same_initial_payload": left["initial_payload_sha256"] == right["initial_payload_sha256"],
                           "same_schema": left["initial_schema_sha256"] == right["initial_schema_sha256"],
                           "same_messages": left["initial_messages_sha256"] == right["initial_messages_sha256"],
                           "baseline_correct": left["correct"], "baseline_total_tokens": left["total_tokens"],
                           "baseline_initial_payload_sha256": left["initial_payload_sha256"],
                           "candidate_correct": right["correct"], "candidate_total_tokens": right["total_tokens"],
                           "candidate_initial_payload_sha256": right["initial_payload_sha256"],
                           "tokens_saved": left["total_tokens"] - right["total_tokens"],
                           "baseline_reads": len(left["read_sources"]), "candidate_reads": len(right["read_sources"])})
    return result


def independent_stability(metrics, arms, checks):
    index = metric_index(metrics, checks)
    cases = []
    for entry, mode in sorted({(row["entry"], row["mode"]) for row in metrics}):
        if (entry, mode, 1) not in index or (entry, mode, 2) not in index:
            continue
        first, second = index[entry, mode, 1], index[entry, mode, 2]
        same = first["initial_payload_sha256"] == second["initial_payload_sha256"]
        checks.true(same, entry + "/" + mode + ": identical actual repeated input")
        outcome = { (True, True): "both_correct", (True, False): "repeat1_only_correct",
                    (False, True): "repeat2_only_correct", (False, False): "both_wrong" }[first["correct"], second["correct"]]
        cases.append({"entry": entry, "mode": mode, "correctness": outcome, "same_initial_payload": same,
                      "same_result": core.canonical(first["result"]) == core.canonical(second["result"]),
                      "repeat1_tokens": first["total_tokens"], "repeat2_tokens": second["total_tokens"],
                      "repeat2_minus_repeat1_tokens": second["total_tokens"] - first["total_tokens"],
                      "repeat1_correct": first["correct"], "repeat2_correct": second["correct"],
                      "repeat1_reads": len(first["read_sources"]), "repeat2_reads": len(second["read_sources"])})
    categories = ("both_correct", "repeat1_only_correct", "repeat2_only_correct", "both_wrong")
    groups = {}
    for mode in arms:
        group = [row for row in cases if row["mode"] == mode]
        groups[mode] = {"n": len(group), **{category: sum(row["correctness"] == category for row in group) for category in categories}}
    return {"cases": cases, "arms": groups}


def initial_payload_pairs(run, entries, protocol, metrics, checks):
    indexed = metric_index(metrics, checks)
    records = []
    for repeat in range(1, protocol["repeats"] + 1):
        for identifier, entry in sorted(entries.items()):
            for baseline, candidate in itertools.combinations(protocol["arms"], 2):
                paths = {arm: run / "trials" / (identifier + "--" + arm + "--r" + str(repeat)) / "call-1" / "requests.jsonl"
                         for arm in (baseline, candidate)}
                if not all(path.exists() for path in paths.values()):
                    continue
                requests = {arm: core.one(path, checks) for arm, path in paths.items()}
                equal = core.canonical(requests[baseline]["payload"]) == core.canonical(requests[candidate]["payload"])
                same_messages = core.canonical(entry["modes"][baseline]["messages"]) == core.canonical(entry["modes"][candidate]["messages"])
                checks.equal(equal, same_messages, identifier + ": actual payload equality within repeat " + str(repeat))
                record = {"entry": identifier, "repeat": repeat, "baseline": baseline, "candidate": candidate,
                          "same_initial_payload": equal, "baseline_payload_sha256": requests[baseline]["payload_sha256"],
                          "candidate_payload_sha256": requests[candidate]["payload_sha256"]}
                if all((identifier, arm, repeat) in indexed for arm in (baseline, candidate)):
                    for arm, prefix in ((baseline, "baseline"), (candidate, "candidate")):
                        row = indexed[identifier, arm, repeat]
                        record[prefix + "_correct"] = row["correct"]
                        record[prefix + "_tokens"] = row["total_tokens"]
                records.append(record)
    return records

def audit(run, include_gate=True):
    run = Path(run).resolve()
    completed, stopped = (run / "summary.json").exists(), (run / "failure.json").exists()
    if completed == stopped:
        raise ValueError("Exactly one terminal summary/failure is required; no final audit of an active run")
    artifact_hashes = {str(path.relative_to(run)): core.sha(path) for path in run.rglob("*.json*") if "code_snapshot" not in path.parts}
    checks = core.Checks()
    protocol = core.read(run / "protocol.json")
    failure = core.read(run / "failure.json") if stopped else None
    drift = core.verify_freeze(run, protocol, stopped, "" if failure is None else failure["failure"], checks)
    snapshot_files = {str(path.relative_to(run / "code_snapshot")) for path in (run / "code_snapshot").rglob("*") if path.is_file()}
    checks.equal(snapshot_files, set(protocol["source_hashes"]), "exact frozen source inventory")
    rows = core.read(run / "prepared.json")
    entries = {row["id"]: row for row in rows}
    checks.equal(len(entries), len(rows), "unique prepared entries")
    inputs = verify_inputs(run, protocol, entries, checks)
    metrics, partials, started, total = [], [], [], core.counters()
    trial_bytes, missing = {}, False
    for trial in protocol["trials"]:
        folder = run / "trials" / trial["id"]
        if not folder.exists():
            missing = True
            continue
        checks.true(not missing and not partials, trial["id"] + ": contiguous trial prefix")
        started.append(trial["id"])
        metric, partial, costs = replay(folder, trial, entries[trial["entry"]], protocol, total, checks)
        trial_bytes[trial["id"]] = costs
        if metric is None:
            partials.append(partial)
        else:
            metrics.append(metric)
    checks.equal(sorted(path.name for path in (run / "trials").iterdir() if path.is_dir()) if (run / "trials").exists() else [], sorted(started), "no unplanned trials")
    usage = core.read(run / "usage.json")
    expected_usage = {"attempted_requests": total["requests"], "responses": total["responses"],
                      "reported_prompt_tokens": total["prompt_tokens"], "reported_completion_tokens": total["completion_tokens"],
                      "reported_total_tokens": total["total_tokens"], "reported_cached_tokens": total["cached_tokens"],
                      "reported_uncached_prompt_tokens": total["prompt_tokens"] - total["cached_tokens"],
                      "budget_guard": protocol["budget_guard"], "max_requests": protocol["max_requests"],
                      "failed": stopped, "accounting_complete": not stopped and total["requests"] == total["responses"]}
    for key, value in expected_usage.items():
        checks.equal(usage[key], value, "usage ledger " + key)
    checks.true(total["requests"] <= protocol["max_requests"] and total["total_tokens"] <= protocol["budget_guard"], "final budget limits")
    arms = core.aggregate(metrics, protocol["arms"])
    gate_passed = None
    if completed:
        checks.equal(len(metrics), len(protocol["trials"]), "complete declared trial plan")
        checks.equal(partials, [], "no partial trial in completed run")
        expected = {"status": "completed", "kind": protocol["kind"], "scope": protocol["scope"], "contract": protocol["contract"],
                    "schema_contract": protocol["schema_contract"], "requests": total["requests"], "total_tokens": total["total_tokens"],
                    "arms": arms, "trials": metrics, "paired_cases": independent_paired(metrics, protocol["arms"], checks),
                    "stability": independent_stability(metrics, protocol["arms"], checks),
                    "by_repeat": {str(repeat): core.aggregate([metric for metric in metrics if metric["repeat"] == repeat], protocol["arms"])
                                  for repeat in range(1, protocol["repeats"] + 1)}}
        for dimension in ("state", "domain", "layout", "structure"):
            expected["by_" + dimension] = {value: core.aggregate([metric for metric in metrics if metric[dimension] == value], protocol["arms"])
                                          for value in sorted({metric[dimension] for metric in metrics})}
        if protocol["kind"] == "gate":
            gate_passed = len(metrics) == len(entries) and all(metric["correct"] and not metric["incomplete"] for metric in metrics)
            expected["gate_passed"] = gate_passed
        checks.equal(core.read(run / "summary.json"), expected, "independent summary/value scores/citation coverage/pairing")
    else:
        checks.equal(failure["status"], "failed", "terminal stopped status")
        checks.equal(failure["completed"], metrics, "failure completed prefix")
        checks.equal(failure["partial_arms"], arms, "failure arm accounting")
        checks.true(len(partials) <= 1, "one failed trial at most")
        if partials:
            checks.equal(failure["trial"]["id"], partials[-1]["trial"], "failure trial identity")
    pairs = initial_payload_pairs(run, entries, protocol, metrics, checks)
    unpriced = sorted(str(path.parent) for path in run.glob("trials/*/call-*/requests.jsonl") if not (path.parent / "responses.jsonl").exists())
    checks.equal(len(unpriced), total["requests"] - total["responses"], "unknown-price request count")
    unknown = len(unpriced) + len(total["unknown_cost_responses"])
    result = {"status": "passed_completed_run" if completed else "passed_stopped_run", "run": str(run), "kind": protocol["kind"],
              "contract": protocol["contract"], "run_state": "completed" if completed else "stopped", "completed_trials": len(metrics),
              "started_trials": len(started), "planned_repeats": protocol["repeats"], "provider_ledger": total, "partial_trials": partials, "arms": arms,
              "gate_passed": gate_passed, "current_source_drift": drift, **inputs,
              "unknown_cost_request_count": unknown, "unpriced_requests_without_model_response": unpriced,
              "provider_cost_status": "unknown" if unknown else "all_usage_reported", "actual_total_tokens": None if unknown else total["total_tokens"],
              "independent_stability": independent_stability(metrics, protocol["arms"], checks),
              "known_uncommitted_tokens": total["total_tokens"] - sum(metric["total_tokens"] for metric in metrics),
              "trial_byte_costs": trial_bytes, "initial_payload_pairs": pairs,
              "identical_initial_payload_pairs": sum(pair["same_initial_payload"] for pair in pairs),
              "incorrect_targets": [{"trial": metric["id"], "target": key, "actual": metric["actual_answers"].get(key), "expected": metric["expected_answers"][key]}
                                    for metric in metrics for key, correct in metric["target_checks"].items() if not correct],
              "interpretation": "Check text is retained as opaque bounded text and is never interpreted, executed or awarded points. same_result compares the full result including check wording; correctness stability depends only on the original value scorer. Strict declared numeric/text scoring is replayed without stripping units. Reference citation coverage is separate from value correctness. Oracle input uses labels only for the separate reader diagnosis. Bytes are UTF8 serialization/read sizes, never provider tokens. Executed reads after the last allowed response may be present in final messages without another billed request."}
    if include_gate and protocol["kind"] == "pilot":
        gate_path = Path(protocol["gate_run"])
        gate = audit(gate_path, include_gate=False)
        result["gate_audit"] = gate
        checks.true(gate["status"] == "passed_completed_run" and gate["gate_passed"] is True, "required reader gate independently passes")
        gate_protocol = core.read(gate_path / "protocol.json")
        checks.equal((gate_protocol["contract"], gate_protocol["model"], gate_protocol["base_url"]),
                     (protocol["contract"], protocol["model"], protocol["base_url"]), "same gate/pilot contract/model/endpoint")
        gate_entries = {entry["id"]: entry for entry in core.read(gate_path / "prepared.json")}
        checks.equal(set(gate_entries), set(entries), "same gate/pilot entries")
        for identifier in entries:
            for key in ("public", "evaluator", "schema", "answer_keys"):
                checks.equal(gate_entries[identifier][key], entries[identifier][key], identifier + ": same gate/pilot " + key)
        result["reported_tokens_including_gate"] = total["total_tokens"] + gate["provider_ledger"]["total_tokens"]
        result["unknown_cost_requests_including_gate"] = unknown + gate["unknown_cost_request_count"]
    for name, digest in artifact_hashes.items():
        checks.equal(core.sha(run / name), digest, "unchanged run artifact " + name)
    result["input_artifact_sha256"] = artifact_hashes
    result["auditor_sources"] = {str(Path(path).resolve().relative_to(ROOT)): core.sha(path)
                                 for path in (__file__, fixed.__file__, core.__file__, Path(__file__).with_name("audit.py"))}
    result["checks"], result["errors"] = checks.count, checks.errors
    if checks.errors:
        result["status"] = "failed"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.run)
    with args.output.open("xb") as handle:
        handle.write(core.canonical(result) + b"\n")
    print(json.dumps({key: result[key] for key in ("status", "checks", "errors", "kind", "completed_trials", "provider_ledger", "gate_passed", "identical_initial_payload_pairs")}))
    if result["errors"]:
        raise SystemExit(1)
