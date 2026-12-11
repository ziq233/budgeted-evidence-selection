"""Strict reader gate and complete independently ordered repeated comparison.

A new required verification field changes the answer interface. The numeric
instruction, original value scorer and strict transport remain unchanged. Repeated trials are never collapsed or selected by
their outcome. Only explicit run commands can contact the model.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical, _strict_json
from experiments.concord_tree_binding_20261105.wire import Budget, request
from experiments.concord_tree_scoped_20261106 import live_numeric as previous


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("full", "source_bundle", "tree_path_closure", "demand_path_witness_refs",
        "branch_rank_refs", "branch_title_refs")
STATES = ("initial", "parent_changed")
STRUCTURES = ("local_sparse", "cross_source")
SEED, BYTE_BUDGET = 71, 2400
GATE_SEEDS = (2026110700,)
PILOT_SEEDS = (2026110701, 2026110702)
CONTRACT = "branch-checked-reader-two-repeats-v1"
SCHEMA_CONTRACT = "public-answer-object-checked-v1"
CHECK_INSTRUCTION = " For each key, write check before value: give a concise, verifiable summary of the supplied facts and applicable rule, with the explicit calculation or comparison and its result; check must be a nonempty string of at most 800 characters."
compatible = previous.compatible
sha, read, save = previous.sha, previous.read, previous.save
score, render_nodes = previous.score, previous.render_nodes


def schema_for(public):
    schema = previous.schema_for(public)
    for item in schema["properties"]["answers"]["properties"].values():
        item["properties"] = {"check": {"type": "string", "minLength": 1, "maxLength": 800}, **item["properties"]}
        item["required"] = ["check", "value", "evidence_ids"]
    return schema


def decode(value, schema, sources, node_ids, seen_ids):
    action = previous.decode(value, schema, sources, node_ids, seen_ids)
    if action == "answer" and any(not item["check"].strip() for item in value["answers"].values()):
        raise ValueError("Answer check must not be blank")
    return action


def messages_for(public, selection, kind):
    messages = previous.messages_for(public, selection, kind)
    old = "Each key maps to {value, evidence_ids}."
    if messages[0]["content"].count(old) != 1:
        raise ValueError("Preceding answer-interface instruction changed")
    messages[0]["content"] = messages[0]["content"].replace(old, "Each key maps to {check, value, evidence_ids}.")
    messages[0]["content"] += CHECK_INSTRUCTION
    return messages


def select_rows(rows):
    chosen = [row for row in rows if row["seed"] == SEED and row["budget"] == BYTE_BUDGET
              and row["structure"] in STRUCTURES and row["state"] in STATES]
    domains, layouts = sorted({r["domain"] for r in chosen}), sorted({r["layout"] for r in chosen})
    factors = [(r["domain"], r["layout"], r["structure"], r["state"]) for r in chosen]
    expected = set(product(domains, layouts, STRUCTURES, STATES))
    if len(domains) != 4 or len(layouts) != 2 or len(factors) != len(expected) or set(factors) != expected:
        raise ValueError("Expected complete seed71 4-domain x 2-layout x 2-structure x 2-state grid")
    if len({(r["case_id"], r["state"]) for r in chosen}) != len(chosen):
        raise ValueError("Duplicate selected case/state")
    return sorted(chosen, key=lambda row: (row["case_id"], row["state"]))


def trials_for(entries, arms, repeat_seeds):
    trials = []
    for repeat, seed in enumerate(repeat_seeds, 1):
        rng = random.Random(seed)
        ids = sorted(entry["id"] for entry in entries)
        rng.shuffle(ids)
        for entry_id in ids:
            order = list(arms)
            rng.shuffle(order)
            trials.extend({"id": f"{entry_id}--{arm}--r{repeat}", "entry": entry_id,
                           "mode": arm, "repeat": repeat} for arm in order)
    return trials


def entry_for(row, kind):
    # Reuse validation and common public/scoring metadata construction. For a
    # pilot, replace the diagnostic mode entirely with frozen public-selector
    # results; no reference-derived choice enters any algorithm mode.
    entry = previous.entry_for(row, "gate")
    entry["schema"] = schema_for(row["public"])
    if kind == "gate":
        selection = entry["modes"]["oracle_reference"]["selection"]
        entry["modes"]["oracle_reference"]["messages"] = messages_for(row["public"], selection, "gate")
        return entry
    if kind != "pilot":
        raise ValueError("Unknown run kind")
    entry["modes"] = {arm: {"selection": copy.deepcopy(row["modes"][arm]),
                            "messages": messages_for(row["public"], row["modes"][arm], "pilot")} for arm in ARMS}
    return entry


def source_inputs(source_run):
    source_run = Path(source_run).resolve()
    protocol, summary = read(source_run / "protocol.json"), read(source_run / "summary.json")
    if protocol["cohort"] != "holdout" or summary["cohort"] != "holdout":
        raise ValueError("Only the predeclared holdout cohort is eligible")
    if protocol["live_arms"] != list(ARMS) or protocol["live_budget"] != BYTE_BUDGET:
        raise ValueError("Offline predeclared arms or budget differ")
    if sha(source_run / "fixtures.json") != protocol["fixtures_sha256"]:
        raise ValueError("Offline fixture hash differs")
    for name, digest in protocol["source_hashes"].items():
        if sha(ROOT / name) != digest or sha(source_run / "code_snapshot" / name) != digest:
            raise ValueError("Offline source or snapshot changed: " + name)
    for name, digest in protocol["upstream_files"].items():
        if sha(name) != digest:
            raise ValueError("Offline upstream artifact changed: " + name)
    upstream = {str(path): sha(path) for path in sorted(source_run.glob("*.json"))}
    upstream.update(protocol["upstream_files"])
    upstream[str(compatible.REFERENCE)] = sha(compatible.REFERENCE)
    return select_rows(read(source_run / "prepared.json")), protocol, upstream


def design(kind, entries, upstream, offline):
    arms = ["oracle_reference"] if kind == "gate" else list(ARMS)
    seeds = GATE_SEEDS if kind == "gate" else PILOT_SEEDS
    calls, guard = (1, 150000) if kind == "gate" else (3, 1400000)
    trials = trials_for(entries, arms, seeds)
    return {"kind": kind, "contract": CONTRACT, "arms": arms, "max_calls": calls,
            "repeats": len(seeds), "repeat_seeds": list(seeds), "trials": trials,
            "max_requests": len(trials) * calls, "budget_guard": guard,
            "selection": {"seed": SEED, "budget": BYTE_BUDGET, "structures": list(STRUCTURES),
                          "states": list(STATES), "rule": "Complete declared factor grid; no result filtering."},
            "scope": "Reference-labelled single-response reader diagnosis; never algorithm benefit." if kind == "gate" else
                     "Two complete single-seed holdout repeats of compact common Concord-refreshed observations, conditional on the separate reader gate.",
            "gate_rule": "Every case must be correct; all citations must exist and be visible. Valid task errors continue, protocol errors stop, no gate reads execute.",
            "repetition_policy": "Complete independently shuffled rounds, no best-of selection; preserve every trial, pair within each repeat, and report both outcomes per case/arm.",
            "predeclared_pilot_arms": list(ARMS), "upstream_files": upstream,
            "offline_adapter_scope": {key: offline[key] for key in ("cohort", "presentation", "live_selection")},
            "source_directory": "All current source paths only, common across arms and included in provider usage."}


def freeze(output, entries, protocol, config, inherited):
    # Independent freeze: the compatible helper would overwrite the new schema
    # tag. Every inherited source and this runner are still snapshotted exactly.
    hashes = dict(inherited)
    own = compatible.previous.imported_sources()
    own[str(Path(__file__).resolve().relative_to(ROOT))] = sha(__file__)
    for name, digest in own.items():
        if name in hashes and hashes[name] != digest:
            raise ValueError("Imported source differs from inherited freeze: " + name)
        hashes[name] = digest
    for name, digest in hashes.items():
        if sha(ROOT / name) != digest:
            raise ValueError("Source changed before preparation: " + name)
    schema_hashes = {entry["id"]: hashlib.sha256(canonical(entry["schema"])).hexdigest() for entry in entries}
    if len(schema_hashes) != len(entries):
        raise ValueError("Duplicate prepared entry ID")
    protocol = {**protocol, "contract": CONTRACT, "schema_contract": SCHEMA_CONTRACT,
                "model": config.model, "base_url": config.base_url, "source_hashes": hashes,
                "entry_schema_sha256": schema_hashes, "enable_thinking": False,
                "no_retry": True, "no_text_repair": True,
                "check_policy": "Required nonblank bounded verification text; never interpreted, executed, repaired or rewarded. Original value and evidence scoring remain unchanged."}
    if config.api_key.encode() in canonical([entries, protocol]):
        raise ValueError("Credential found in proposed artifacts")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "prepared.json", entries)
    protocol["prepared_sha256"] = sha(output / "prepared.json")
    save(output / "protocol.json", protocol)
    for name, digest in hashes.items():
        raw = (ROOT / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Source changed during freeze: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)
    return {"status": "prepared", "kind": protocol["kind"], "cases": len(entries),
            "trials": len(protocol["trials"]), "max_requests": protocol["max_requests"],
            "budget_guard": protocol["budget_guard"], "schema_contract": SCHEMA_CONTRACT}


def prepare_gate(output, source_run, config=None):
    config = compatible.previous.configured(config)
    rows, offline, upstream = source_inputs(source_run)
    entries = [entry_for(row, "gate") for row in rows]
    return freeze(output, entries, design("gate", entries, upstream, offline), config, offline["source_hashes"])


def require_gate(gate_run, rows, config):
    gate_run = Path(gate_run).resolve()
    protocol, summary = read(gate_run / "protocol.json"), read(gate_run / "summary.json")
    verify(gate_run, protocol, sha(gate_run / "protocol.json"))
    expected = [entry_for(row, "gate") for row in rows]
    if read(gate_run / "prepared.json") != expected:
        raise ValueError("Reader gate does not cover exactly the same inputs and reference evidence")
    if protocol["kind"] != "gate" or protocol["model"] != config.model or protocol["base_url"] != config.base_url:
        raise ValueError("Reader gate protocol/model/endpoint differs")
    if (summary["status"] != "completed" or summary.get("gate_passed") is not True
            or len(summary["trials"]) != len(expected) or summary["requests"] != len(expected)
            or any(not row["correct"] or row["incomplete"] or row["requests"] != 1 for row in summary["trials"])):
        raise ValueError("Oracle reader gate did not pass every declared case; comparison preparation is blocked")
    if {row["id"] for row in summary["trials"]} != {trial["id"] for trial in protocol["trials"]}:
        raise ValueError("Reader gate summary does not cover its frozen plan")
    if (gate_run / "failure.json").exists() or read(gate_run / "usage.json")["failed"]:
        raise ValueError("Stopped reader gate cannot authorize comparison")
    return {str(path): sha(path) for path in sorted(gate_run.rglob("*.json*")) if "code_snapshot" not in path.parts}


def prepare(output, source_run, gate_run, config=None):
    config = compatible.previous.configured(config)
    rows, offline, upstream = source_inputs(source_run)
    upstream.update(require_gate(gate_run, rows, config))
    entries = [entry_for(row, "pilot") for row in rows]
    protocol = design("pilot", entries, upstream, offline)
    protocol["gate_run"] = str(Path(gate_run).resolve())
    return freeze(output, entries, protocol, config, offline["source_hashes"])


def verify(output, protocol, protocol_hash):
    output = Path(output)
    if sha(output / "protocol.json") != protocol_hash or sha(output / "prepared.json") != protocol["prepared_sha256"]:
        raise ValueError("Frozen protocol or inputs changed")
    if protocol["contract"] != CONTRACT or protocol["schema_contract"] != SCHEMA_CONTRACT or protocol["kind"] not in ("gate", "pilot"):
        raise ValueError("Unsupported frozen execution contract")
    entries = read(output / "prepared.json")
    if entries != select_rows(entries):
        raise ValueError("Frozen entries do not match the complete sorted grid")
    arms = ["oracle_reference"] if protocol["kind"] == "gate" else list(ARMS)
    seeds = GATE_SEEDS if protocol["kind"] == "gate" else PILOT_SEEDS
    calls, guard = (1, 150000) if protocol["kind"] == "gate" else (3, 1400000)
    if (protocol["arms"] != arms or protocol["repeat_seeds"] != list(seeds) or protocol["repeats"] != len(seeds)
            or protocol["max_calls"] != calls or protocol["budget_guard"] != guard
            or protocol["max_requests"] != len(entries) * len(arms) * len(seeds) * calls
            or protocol["trials"] != trials_for(entries, arms, seeds)):
        raise ValueError("Frozen repeated plan, arms or limits differ from declared design")
    if len({e["id"] for e in entries}) != len(entries) or set(protocol["entry_schema_sha256"]) != {e["id"] for e in entries}:
        raise ValueError("Duplicate entry or invalid schema registry")
    for entry in entries:
        schema = schema_for(entry["public"])
        if entry["schema"] != schema or entry["answer_keys"] != list(compatible.answer_keys(entry["public"]["question"])):
            raise ValueError("Schema differs from public answer keys")
        if hashlib.sha256(canonical(schema)).hexdigest() != protocol["entry_schema_sha256"][entry["id"]]:
            raise ValueError("Frozen entry schema hash differs")
    for name, digest in protocol["source_hashes"].items():
        if sha(ROOT / name) != digest or sha(output / "code_snapshot" / name) != digest:
            raise ValueError("Frozen source changed: " + name)
    for name, digest in protocol["upstream_files"].items():
        if sha(name) != digest:
            raise ValueError("Frozen upstream artifact changed: " + name)


def initial_request(folder, entry, arm, protocol):
    lines = (Path(folder) / "call-1" / "requests.jsonl").read_text().splitlines()
    if len(lines) != 1:
        raise ValueError("Expected one initial request record")
    record = _strict_json(lines[0])
    payload = record["payload"]
    raw = canonical(payload)
    if record["payload_sha256"] != hashlib.sha256(raw).hexdigest() or record["serialized_bytes"] != len(raw):
        raise ValueError("Initial request log hash or byte count differs")
    expected = {"model": protocol["model"], "messages": arm["messages"], "temperature": 0, "stream": False,
                "enable_thinking": False, "response_format": {"type": "json_schema", "json_schema": {
                    "name": "research_action", "strict": True, "schema": entry["schema"]}}}
    if payload != expected:
        raise ValueError("Actual initial payload differs from frozen public input and schema")
    return {"initial_payload_sha256": record["payload_sha256"],
            "initial_schema_sha256": hashlib.sha256(canonical(payload["response_format"]["json_schema"]["schema"])).hexdigest(),
            "initial_messages_sha256": hashlib.sha256(canonical(payload["messages"])).hexdigest()}


def indexed(rows):
    result = {(r["entry"], r["mode"], r["repeat"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate case/arm/repeat metrics")
    return result


def paired(rows, arms):
    by_key, pairs = indexed(rows), []
    for entry, repeat in sorted({(r["entry"], r["repeat"]) for r in rows}):
        for baseline, candidate in combinations(arms, 2):
            if not all((entry, arm, repeat) in by_key for arm in (baseline, candidate)):
                continue
            left, right = by_key[entry, baseline, repeat], by_key[entry, candidate, repeat]
            pairs.append({"entry": entry, "repeat": repeat, "baseline": baseline, "candidate": candidate,
                          "same_initial_payload": left["initial_payload_sha256"] == right["initial_payload_sha256"],
                          "same_schema": left["initial_schema_sha256"] == right["initial_schema_sha256"],
                          "same_messages": left["initial_messages_sha256"] == right["initial_messages_sha256"],
                          **{prefix + "_" + key: row[key] for prefix, row in (("baseline", left), ("candidate", right))
                             for key in ("correct", "total_tokens", "initial_payload_sha256")},
                          "tokens_saved": left["total_tokens"] - right["total_tokens"],
                          "baseline_reads": len(left["read_sources"]), "candidate_reads": len(right["read_sources"])})
    return pairs


def stability(rows, arms):
    by_key, cases = indexed(rows), []
    for entry, mode in sorted({(r["entry"], r["mode"]) for r in rows}):
        if not all((entry, mode, repeat) in by_key for repeat in (1, 2)):
            continue
        first, second = by_key[entry, mode, 1], by_key[entry, mode, 2]
        same_payload = first["initial_payload_sha256"] == second["initial_payload_sha256"]
        if not same_payload:
            raise ValueError("Repeated case/arm initial payload differs")
        classification = "both_correct" if first["correct"] and second["correct"] else (
            "repeat1_only_correct" if first["correct"] else "repeat2_only_correct" if second["correct"] else "both_wrong")
        cases.append({"entry": entry, "mode": mode, "correctness": classification, "same_initial_payload": same_payload,
                      "same_result": canonical(first["result"]) == canonical(second["result"]),
                      "repeat1_tokens": first["total_tokens"], "repeat2_tokens": second["total_tokens"],
                      "repeat2_minus_repeat1_tokens": second["total_tokens"] - first["total_tokens"],
                      "repeat1_correct": first["correct"], "repeat2_correct": second["correct"],
                      "repeat1_reads": len(first["read_sources"]), "repeat2_reads": len(second["read_sources"])})
    categories = ("both_correct", "repeat1_only_correct", "repeat2_only_correct", "both_wrong")
    return {"cases": cases, "arms": {mode: {"n": sum(r["mode"] == mode for r in cases),
               **{category: sum(r["mode"] == mode and r["correctness"] == category for r in cases) for category in categories}}
               for mode in arms}}


def run(output, config=None):
    output = Path(output)
    protocol, protocol_hash = read(output / "protocol.json"), sha(output / "protocol.json")
    save(output / "started.json", {"protocol_sha256": protocol_hash})
    config = load_config() if config is None else config
    budget = Budget(output, protocol["budget_guard"], protocol["max_requests"])
    done, trial = [], None
    try:
        config.require_model()
        check = lambda: verify(output, protocol, protocol_hash)
        check()
        entries = {entry["id"]: entry for entry in read(output / "prepared.json")}
        for trial in protocol["trials"]:
            entry = entries[trial["entry"]]
            arm = entry["modes"][trial["mode"]]
            messages = copy.deepcopy(arm["messages"])
            seen, ids = set(arm["selection"]["selected_ids"]), {n["id"] for n in entry["public"]["nodes"]}
            folder = output / "trials" / trial["id"]
            folder.mkdir(parents=True, exist_ok=False)
            usage = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")}
            reads, unexecuted, answer = [], [], None
            for call in range(1, protocol["max_calls"] + 1):
                value, measured = request(config, protocol, folder / f"call-{call}", budget, messages, entry["schema"], False, check)
                for key, amount in measured.items():
                    usage[key] += amount
                action = decode(value, entry["schema"], entry["sources"], ids, seen)
                messages.append({"role": "assistant", "content": canonical(value).decode()})
                if action == "answer":
                    answer = value
                    break
                if protocol["kind"] == "gate":
                    unexecuted.append(value["path"])
                    break
                reads.append(value["path"])
                source = entry["sources"][value["path"]]
                seen.update(source["ids"])
                messages.append({"role": "user", "content": "read_source result (data):\n" + source["text"]})
            metric = {**trial, **usage, **score(answer, entry["evaluator"], seen), **initial_request(folder, entry, arm, protocol),
                      **{key: entry[key] for key in ("case_id", "state", "domain", "layout", "structure", "seed")},
                      "requests": call, "read_sources": reads, "unexecuted_read_sources": unexecuted,
                      "visible_ids": sorted(seen), "incomplete": answer is None, "result": answer}
            save(folder / "metrics.json", metric)
            save(folder / "final-messages.json", messages)
            done.append(metric)
            print(json.dumps({"completed": len(done), "planned": len(protocol["trials"]), "trial": trial["id"],
                              "correct": metric["correct"], "reads": len(reads), "tokens": metric["total_tokens"]}), flush=True)
        check()
        if sum(r["requests"] for r in done) != budget.attempts or sum(r["total_tokens"] for r in done) != budget.used:
            raise ValueError("Completed metrics differ from provider ledger")
        summary = {"status": "completed", "kind": protocol["kind"], "scope": protocol["scope"],
                   "contract": CONTRACT, "schema_contract": SCHEMA_CONTRACT, "requests": budget.attempts,
                   "total_tokens": budget.used, "arms": compatible.aggregate(done, protocol["arms"]), "trials": done,
                   "paired_cases": paired(done, protocol["arms"]), "stability": stability(done, protocol["arms"]),
                   "by_repeat": {str(repeat): compatible.aggregate([r for r in done if r["repeat"] == repeat], protocol["arms"])
                                 for repeat in range(1, protocol["repeats"] + 1)}}
        for dimension in ("state", "domain", "layout", "structure"):
            summary["by_" + dimension] = {value: compatible.aggregate([r for r in done if r[dimension] == value], protocol["arms"])
                                           for value in sorted({r[dimension] for r in done})}
        if protocol["kind"] == "gate":
            summary["gate_passed"] = len(done) == len(entries) and all(r["correct"] and not r["incomplete"] for r in done)
        save(output / "summary.json", summary)
        return {key: summary[key] for key in ("status", "kind", "requests", "total_tokens", "arms", *(["gate_passed"] if protocol["kind"] == "gate" else []))}
    except Exception as exc:
        reason = config.redact(type(exc).__name__ + ": " + str(exc))
        if not budget.failed:
            budget.stop(reason)
        save(output / "failure.json", {"status": "failed", "failure": reason, "trial": trial,
                                       "completed": done, "partial_arms": compatible.aggregate(done, protocol["arms"])})
        raise RuntimeError(reason) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare-gate", "prepare", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--gate-run", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        result = run(args.output)
    else:
        if args.source_run is None:
            parser.error("Preparation requires --source-run")
        if args.action == "prepare-gate":
            result = prepare_gate(args.output, args.source_run)
        else:
            if args.gate_run is None:
                parser.error("Comparison preparation requires --gate-run")
            result = prepare(args.output, args.source_run, args.gate_run)
    print(json.dumps(result, ensure_ascii=False))
