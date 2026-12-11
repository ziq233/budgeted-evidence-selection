"""Frozen oracle-reader gate and scoped-selector comparison; no automatic API.

The gate intentionally selects reference-labelled evidence, solely to diagnose
reading. Its costs and scores are separate from algorithm results. A valid
wrong answer does not terminate that diagnostic; a protocol error does.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from itertools import product
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_binding_20261105.wire import Budget, request
from experiments.concord_tree_generalization_20261106 import live_compatible as compatible
from .presentation import view


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("full", "source_bundle", "tree_path_closure", "demand_source_refs",
        "demand_path_witness_refs", "demand_scoped_refs")
STATES = ("initial", "parent_changed")
STRUCTURES = ("local_sparse", "cross_source")
SEED = 61
BYTE_BUDGET = 2400
ORDER_SEED = 2026110619
CONTRACT = "scoped-oracle-gate-numeric-v1"
NUMERIC_INSTRUCTION = " For every numeric answer, value must contain only the number (digits and any required sign or decimal point), with no unit or explanation; nonnumeric answers must use the literal value requested by the question."
SCHEMA_CONTRACT = compatible.SCHEMA_CONTRACT
sha, read, save = compatible.sha, compatible.read, compatible.save
schema_for, decode, score = compatible.schema_for, compatible.decode, compatible.score
sources_for = compatible.sources_for
render_nodes = compatible.previous.render_nodes


def select_rows(rows):
    chosen = [row for row in rows if row["seed"] == SEED and row["budget"] == BYTE_BUDGET
              and row["structure"] in STRUCTURES and row["state"] in STATES]
    domains, layouts = sorted({r["domain"] for r in chosen}), sorted({r["layout"] for r in chosen})
    actual = [(r["domain"], r["layout"], r["structure"], r["state"]) for r in chosen]
    expected = set(product(domains, layouts, STRUCTURES, STATES))
    if len(domains) != 3 or len(layouts) != 2 or len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Expected complete seed61 3-domain x 2-layout x 2-structure x 2-state grid")
    if len({(r["case_id"], r["state"]) for r in chosen}) != len(chosen):
        raise ValueError("Duplicate selected case/state")
    return sorted(chosen, key=lambda row: (row["case_id"], row["state"]))


def trials_for(entries, arms, seed):
    rng = random.Random(seed)
    ids = sorted(entry["id"] for entry in entries)
    rng.shuffle(ids)
    result = []
    for entry_id in ids:
        order = list(arms)
        rng.shuffle(order)
        result.extend({"id": entry_id + "--" + arm, "entry": entry_id, "mode": arm, "repeat": 1} for arm in order)
    return result


def messages_for(public, selection, kind):
    messages = compatible.messages_for(public, selection, 1 if kind == "gate" else 3)
    messages[0]["content"] += NUMERIC_INSTRUCTION
    if kind == "gate":
        messages[0]["content"] += " This is a one-response reader diagnostic. No read_source result will be supplied; answer using the visible observations."
    return messages


def entry_for(row, kind):
    public = row["public"]
    if public != view(public, "document"):
        raise ValueError("Input is not the common natural document presentation")
    schema = schema_for(public)
    keys = list(compatible.answer_keys(public["question"]))
    if set(keys) != set(row["evaluator"]["answers"]):
        raise ValueError("Scoring keys differ from the explicit public question")
    required = row["evaluator"]["required_ids"]
    ids = [node["id"] for node in public["nodes"]]
    if not required or len(required) != len(set(required)) or not set(required) <= set(ids):
        raise ValueError("Invalid reference evidence IDs")
    score(None, row["evaluator"], set())
    if kind == "gate":
        kept = [node_id for node_id in ids if node_id in set(required)]
        raw = render_nodes(public, kept)
        selections = {"oracle_reference": {"selected_ids": kept, "rendered": raw,
                                           "charged_bytes": len(raw.encode()), "mode": "oracle_reference",
                                           "reference_labelled_diagnostic_only": True}}
    else:
        selections = {arm: copy.deepcopy(row["modes"][arm]) for arm in ARMS}
    modes = {arm: {"selection": selection, "messages": messages_for(public, selection, kind)}
             for arm, selection in selections.items()}
    return {**{key: copy.deepcopy(row[key]) for key in
               ("case_id", "state", "domain", "layout", "structure", "seed", "budget", "public", "evaluator")},
            "id": row["case_id"] + "--" + row["state"], "sources": sources_for(public),
            "schema": schema, "answer_keys": keys, "modes": modes}


def source_inputs(source_run):
    source_run = Path(source_run).resolve()
    protocol = read(source_run / "protocol.json")
    summary = read(source_run / "summary.json")
    if protocol["cohort"] != "holdout" or summary["cohort"] != "holdout":
        raise ValueError("Only the predeclared holdout cohort is eligible")
    if protocol["live_arms"] != list(ARMS) or protocol["live_budget"] != BYTE_BUDGET:
        raise ValueError("Offline predeclared arms or byte budget differ")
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


def freeze(output, entries, protocol, config, inherited):
    hashes = dict(inherited)
    own = compatible.previous.imported_sources()
    own[str(Path(__file__).resolve().relative_to(ROOT))] = sha(__file__)
    for name, digest in own.items():
        if name in hashes and hashes[name] != digest:
            raise ValueError("Imported source differs from offline freeze: " + name)
        hashes[name] = digest
    for name, digest in hashes.items():
        if sha(ROOT / name) != digest:
            raise ValueError("Frozen source changed before preparation: " + name)
    protocol = {**protocol, "contract": CONTRACT, "schema_contract": SCHEMA_CONTRACT,
                "model": config.model, "base_url": config.base_url, "source_hashes": hashes,
                "entry_schema_sha256": {e["id"]: hashlib.sha256(canonical(e["schema"])).hexdigest() for e in entries},
                "no_retry": True, "no_text_repair": True, "enable_thinking": False}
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
        target = output / "code_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(raw)
    return {"status": "prepared", "kind": protocol["kind"], "entries": len(entries),
            "trials": len(protocol["trials"]), "max_requests": protocol["max_requests"], "budget_guard": protocol["budget_guard"]}


def design(kind, entries, upstream, offline):
    arms = ["oracle_reference"] if kind == "gate" else list(ARMS)
    max_calls = 1 if kind == "gate" else 3
    trials = trials_for(entries, arms, ORDER_SEED)
    return {"kind": kind, "arms": arms, "max_calls": max_calls, "trials": trials,
            "max_requests": len(trials) * max_calls, "budget_guard": 150000 if kind == "gate" else 600000,
            "random_seed": ORDER_SEED, "selection": {"seed": SEED, "budget": BYTE_BUDGET,
                "structures": list(STRUCTURES), "states": list(STATES), "rule": "Complete declared factor grid; no result filtering."},
            "scope": "Reference-labelled reader diagnosis only; never algorithm benefit." if kind == "gate" else
                     "Exploratory single-repeat compact continuation of common Concord-refreshed observations, conditional on the separate reader gate.",
            "gate_rule": "All selected cases correct after one answer; citations must exist and already be visible. No reads executed. Task errors continue; protocol errors stop.",
            "predeclared_pilot_arms": list(ARMS), "upstream_files": upstream,
            "offline_adapter_scope": {key: offline[key] for key in ("cohort", "presentation", "live_selection")},
            "source_directory": "All source paths only, identical across arms and charged in provider usage.",
            "evidence_scoring": "Specified reference citation coverage and visibility are separate from value correctness."}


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
        raise ValueError("Reader gate does not cover the same frozen public inputs and references")
    if protocol["kind"] != "gate" or protocol["model"] != config.model or protocol["base_url"] != config.base_url:
        raise ValueError("Reader gate protocol/model/endpoint differs")
    if (summary["status"] != "completed" or summary.get("gate_passed") is not True
            or len(summary["trials"]) != len(expected) or summary["requests"] != len(expected)
            or any(not m["correct"] or m["incomplete"] or m["requests"] != 1 for m in summary["trials"])):
        raise ValueError("Oracle reader gate did not pass every declared case; comparison preparation is blocked")
    expected_ids = {trial["id"] for trial in protocol["trials"]}
    if {metric["id"] for metric in summary["trials"]} != expected_ids:
        raise ValueError("Reader gate summary does not cover its plan")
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
        raise ValueError("Frozen entries are not the complete sorted declared grid")
    arms = ["oracle_reference"] if protocol["kind"] == "gate" else list(ARMS)
    calls, guard = (1, 150000) if protocol["kind"] == "gate" else (3, 600000)
    if (protocol["arms"] != arms or protocol["max_calls"] != calls or protocol["budget_guard"] != guard
            or protocol["max_requests"] != len(entries) * len(arms) * calls
            or protocol["trials"] != trials_for(entries, arms, ORDER_SEED)):
        raise ValueError("Frozen plan, arms, counts or limits differ from declared grid")
    if len({e["id"] for e in entries}) != len(entries) or set(protocol["entry_schema_sha256"]) != {e["id"] for e in entries}:
        raise ValueError("Duplicate entry or invalid schema registry")
    for entry in entries:
        schema = schema_for(entry["public"])
        if entry["schema"] != schema or entry["answer_keys"] != list(compatible.answer_keys(entry["public"]["question"])):
            raise ValueError("Schema differs from explicit public answer keys")
        if hashlib.sha256(canonical(schema)).hexdigest() != protocol["entry_schema_sha256"][entry["id"]]:
            raise ValueError("Frozen entry schema hash differs")
    for name, digest in protocol["source_hashes"].items():
        if sha(ROOT / name) != digest or sha(output / "code_snapshot" / name) != digest:
            raise ValueError("Frozen source changed: " + name)
    for name, digest in protocol["upstream_files"].items():
        if sha(name) != digest:
            raise ValueError("Frozen upstream artifact changed: " + name)


def run(output, config=None):
    output = Path(output)
    protocol = read(output / "protocol.json")
    protocol_hash = sha(output / "protocol.json")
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
            seen = set(arm["selection"]["selected_ids"])
            ids = {node["id"] for node in entry["public"]["nodes"]}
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
            metric = {**trial, **usage, **score(answer, entry["evaluator"], seen),
                      **{key: entry[key] for key in ("case_id", "state", "domain", "layout", "structure", "seed")},
                      "requests": call, "read_sources": reads, "unexecuted_read_sources": unexecuted,
                      "visible_ids": sorted(seen), "incomplete": answer is None, "result": answer}
            save(folder / "metrics.json", metric)
            save(folder / "final-messages.json", messages)
            done.append(metric)
            print(json.dumps({"completed": len(done), "planned": len(protocol["trials"]), "trial": trial["id"],
                              "correct": metric["correct"], "reads": len(reads), "tokens": metric["total_tokens"]}), flush=True)
        check()
        if sum(row["requests"] for row in done) != budget.attempts or sum(row["total_tokens"] for row in done) != budget.used:
            raise ValueError("Completed metrics differ from provider ledger")
        summary = {"status": "completed", "kind": protocol["kind"], "scope": protocol["scope"],
                   "contract": CONTRACT, "schema_contract": SCHEMA_CONTRACT,
                   "requests": budget.attempts, "total_tokens": budget.used,
                   "arms": compatible.aggregate(done, protocol["arms"]), "trials": done,
                   "paired_cases": compatible.paired(done, entries, protocol["arms"])}
        for dimension in ("state", "domain", "layout", "structure"):
            summary["by_" + dimension] = {value: compatible.aggregate([r for r in done if r[dimension] == value], protocol["arms"])
                                           for value in sorted({r[dimension] for r in done})}
        if protocol["kind"] == "gate":
            summary["gate_passed"] = len(done) == len(entries) and all(row["correct"] and not row["incomplete"] for row in done)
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
