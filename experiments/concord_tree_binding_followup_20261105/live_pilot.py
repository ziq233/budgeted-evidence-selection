"""Exploratory five-arm pilot on a complete compatible structural subset.

Selection uses only frozen operation/structure/budget factors. This is twelve
cases, one repetition, not a held-out estimate for the entire structural suite.
Old histories are rendered as compact current observations identically in all
arms. Labels are retained solely for scoring, never in messages or selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_binding_20261105.benchmark import SCHEMA, SYSTEM, decode
from experiments.concord_tree_binding_20261105.confirm import score
from experiments.concord_tree_binding_20261105.wire import Budget, request, validate
from .protocol_probe import ROOT, read, save, sha, _project_sources


PREVIOUS = ROOT / "runs/concord-tree-binding-followup-20261105/structural-v1"
PROBE = ROOT / "runs/concord-tree-binding-protocol-probe-20261105-v1"
MODES = ("stock", "identity_complete_nav", "tree_bundle_nav", "item_flat_bundle", "item_routed_bundle")
REFERENCES = ("named", "alias", "descriptive")
LAYOUTS = ("together", "split")
SEEDS = (21, 22)
BYTE_BUDGET = 4800
CALLS_PER_TRIAL = 4
BUDGET_GUARD = 400000
RANDOM_SEED = 2026110583


def select_cases(prepared):
    selected = [entry for entry in prepared
                if entry["budget"] == BYTE_BUDGET
                and entry["case"]["factors"]["operation"] == "sum"
                and entry["case"]["factors"]["structure"] == "local_sparse"]
    factors = [(entry["case"]["factors"]["reference"],
                entry["case"]["factors"]["descriptor_placement"], entry["case"]["seed"])
               for entry in selected]
    expected = set(itertools.product(REFERENCES, LAYOUTS, SEEDS))
    if len(selected) != 12 or set(factors) != expected or len(set(factors)) != len(factors):
        raise ValueError("Compatible subset is not the complete frozen 3 x 2 x 2 factorial")
    if len({entry["id"] for entry in selected}) != 12:
        raise ValueError("Duplicate structural case IDs")
    return sorted(selected, key=lambda entry: entry["id"])


def check_compatibility(entry):
    case = entry["case"]
    conditions = case["evaluator"]["conditions"]
    if case["factors"]["target_count"] != 3 or len(conditions) != 3:
        raise ValueError("Existing answer schema requires exactly three observations")
    # The existing numeric score binds source to the condition's source.
    # Cross-source value references require another scoring contract and are excluded.
    if any(item["value_source"] != item["source"] for item in conditions):
        raise ValueError("Local-source schema cannot score a cross-source allocation task")
    answer = {"action": "answer", "path": None,
              "items": [{"item": i, "source": item["source"],
                         "observed_load": item["observed_load"], "threshold": item["public_threshold"],
                         "high_band": item["observed_load"] >= item["public_threshold"],
                         "selected_value": item["selected_value"]}
                        for i, item in enumerate(conditions, 1)],
              "value": case["evaluator"]["answer"]}
    validate(answer, SCHEMA)
    decode(answer, entry["sources"])
    result = score(answer, case)
    if not all(result[key] for key in ("correct", "all_fields_correct", "sum_consistent")):
        raise ValueError("Frozen task labels do not satisfy the existing answer contract")


def render_arm(entry, mode):
    """Public-only rendering: never consult entry['case']['evaluator']."""
    statistics = entry["modes"][mode]["statistics"]
    navigation = statistics["navigation"]["content"]
    parts = {int(index): value for index, value in entry["parts"].items()}
    selected = {tuple(position) for position in statistics["kept_positions"]}
    available = {(index, j) for index, values in parts.items()
                 for j, part in enumerate(values) if part["scope"] is not None}
    if not selected <= available:
        raise ValueError("Frozen selection contains unavailable observation positions")
    raw = []
    for index, entries in sorted(parts.items()):
        for j, part in enumerate(entries):
            if (index, j) not in selected:
                continue
            for source, _version in part["scope"]["sources"]:
                if source not in entry["sources"] or part["text"] not in entry["sources"][source]:
                    raise ValueError("Selected raw evidence is not in its declared current source")
            raw.append(part["text"])
    content = ("Available source directory (data):\n" + navigation
               + "\nVisible observations (data):\n" + "\n".join(raw)
               + "\nQuestion:\n" + entry["case"]["question"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def _upstream_files(previous, probe):
    files = [previous / name for name in ("protocol.json", "prepared.json", "rows.json", "fixtures.json")]
    files += [probe / name for name in ("protocol.json", "summary.json", "usage.json")]
    return {str(path.resolve().relative_to(ROOT)): sha(path) for path in files}


def _verify_previous(previous):
    protocol = read(previous / "protocol.json")
    if sha(previous / "fixtures.json") != protocol["fixtures_sha256"]:
        raise ValueError("Structural fixture file differs from frozen protocol")
    for name, digest in protocol["source_hashes"].items():
        if sha(ROOT / name) != digest or sha(previous / "code_snapshot" / name) != digest:
            raise ValueError("Structural selector source differs from its freeze: " + name)
    return protocol


def prepare(output, config=None, previous=PREVIOUS, probe=PROBE):
    output, previous, probe = Path(output), Path(previous), Path(probe)
    predecessor = _verify_previous(previous)
    gate = read(probe / "summary.json")
    if not gate["gate_passed"] or gate["requests"] != 2:
        raise ValueError("Two-request protocol smoke gate has not passed")
    upstream = _upstream_files(previous, probe)
    old_rows = read(previous / "rows.json")
    cases = select_cases(read(previous / "prepared.json"))
    prepared, rows = [], []
    for entry in cases:
        check_compatibility(entry)
        directories = {entry["modes"][mode]["statistics"]["navigation"]["content"] for mode in MODES}
        if len(directories) != 1:
            raise ValueError("Arms do not share an identical public source directory")
        arms = {}
        positions = {tuple(item["position"]): item["id"] for item in entry["positions"]}
        for mode in MODES:
            matching = [row for row in old_rows if row["case"] == entry["case"]["id"]
                        and row["budget"] == BYTE_BUDGET and row["mode"] == mode]
            if len(matching) != 1:
                raise ValueError("Expected one frozen offline row per case and arm")
            statistics = entry["modes"][mode]["statistics"]
            kept_ids = sorted(positions[tuple(p)] for p in statistics["kept_positions"])
            if kept_ids != sorted(matching[0]["kept_ids"]):
                raise ValueError("Frozen selection differs from its offline result row")
            arms[mode] = {"messages": render_arm(entry, mode), "statistics": statistics}
            rows.append({**matching[0], "pilot_case": entry["id"]})
        prepared.append({"id": entry["id"], "question": entry["case"]["question"],
                         "factors": entry["case"]["factors"], "seed": entry["case"]["seed"],
                         "evaluator": entry["case"]["evaluator"],
                         "sources": entry["sources"], "modes": arms})
    rng = random.Random(RANDOM_SEED)
    order = [entry["id"] for entry in prepared]
    rng.shuffle(order)
    trials = []
    for case_id in order:
        arms = list(MODES)
        rng.shuffle(arms)
        trials.extend({"id": f"{case_id}--r1--{mode}", "case": case_id, "mode": mode, "repeat": 1}
                      for mode in arms)
    if len(trials) != 60:
        raise ValueError("Expected exactly sixty predeclared single-repeat trials")
    config = load_config() if config is None else config
    config.require_model()
    smoke_protocol = read(probe / "protocol.json")
    if config.model != smoke_protocol["model"] or config.base_url != smoke_protocol["base_url"]:
        raise ValueError("Pilot model/endpoint differs from the passed protocol smoke test")
    hashes = dict(predecessor["source_hashes"])
    local_paths = set(_project_sources()) | {Path(__file__).resolve()}
    for path in local_paths:
        name, digest = str(path.relative_to(ROOT)), sha(path)
        if name in hashes and hashes[name] != digest:
            raise ValueError("Imported source conflicts with structural freeze: " + name)
        hashes[name] = digest
    output.mkdir(parents=True, exist_ok=False)
    save(output / "prepared.json", prepared)
    save(output / "rows.json", rows)
    protocol = {
        "model": config.model, "base_url": config.base_url, "schema": copy.deepcopy(SCHEMA),
        "source_hashes": hashes, "upstream_files": upstream,
        "prepared_sha256": sha(output / "prepared.json"), "rows_sha256": sha(output / "rows.json"),
        "modes": list(MODES), "trials": trials, "random_seed": RANDOM_SEED,
        "budget_guard": BUDGET_GUARD, "max_requests": 60 * CALLS_PER_TRIAL,
        "continuation_max_calls": CALLS_PER_TRIAL, "enable_thinking": False,
        "no_retry": True, "no_text_repair": True, "source_updates_tested": False,
        "selection": {"operation": "sum", "structure": "local_sparse", "budget": BYTE_BUDGET,
                      "references": list(REFERENCES), "descriptor_placements": list(LAYOUTS),
                      "seeds": list(SEEDS), "rule": "Complete compatibility-defined factorial; no coverage/outcome filtering."},
        "scope": "Exploratory structural subset, twelve cases and one repeat, not whole-suite holdout performance or native Concord end-to-end evidence.",
        "rendering": "All arms use the identical existing JSON-action interface, public directory, compact current raw observations, and complete source reads. Old assistant/tool history is omitted identically.",
        "labels": "Evaluator labels are used only for compatibility checks and scoring, never selection or model messages.",
        "metrics": "Report exact final, all numeric/source fields, sum consistency, incomplete trials, reads, all provider input/output/cache token usage, and requests separately.",
        "interpretation": "A single repeat is exploratory. Do not claim stable savings if quality drops, or tree-storage necessity from source-aware routing.",
    }
    if config.api_key.encode() in canonical([protocol, prepared, rows]):
        raise ValueError("Credential found in pilot artifacts")
    save(output / "protocol.json", protocol)
    for name, digest in hashes.items():
        contents = (ROOT / name).read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError("Project source changed while freezing pilot: " + name)
        target = output / "code_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(contents)
    return {"status": "prepared", "cases": 12, "trials": 60, "max_requests": 240, "budget_guard": BUDGET_GUARD}


def verify(output, protocol, protocol_hash):
    if sha(output / "protocol.json") != protocol_hash:
        raise ValueError("Frozen pilot protocol changed")
    for name in ("prepared", "rows"):
        if sha(output / (name + ".json")) != protocol[name + "_sha256"]:
            raise ValueError("Frozen pilot " + name + " changed")
    if protocol["schema"] != SCHEMA or protocol["modes"] != list(MODES):
        raise ValueError("Pilot schema or arms differ from frozen design")
    if (protocol["budget_guard"] != BUDGET_GUARD or protocol["max_requests"] != 240
            or protocol["continuation_max_calls"] != CALLS_PER_TRIAL or len(protocol["trials"]) != 60):
        raise ValueError("Pilot limits differ from fixed design")
    for name, digest in protocol["source_hashes"].items():
        if sha(ROOT / name) != digest or sha(output / "code_snapshot" / name) != digest:
            raise ValueError("Frozen pilot source changed: " + name)
    for name, digest in protocol["upstream_files"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Frozen predecessor artifact changed: " + name)


def aggregate(done):
    result = {}
    for mode in MODES:
        rows = [row for row in done if row["mode"] == mode]
        result[mode] = {
            "n": len(rows), "correct": sum(row["correct"] for row in rows),
            "all_fields_correct": sum(row["all_fields_correct"] for row in rows),
            "sum_consistent": sum(row["sum_consistent"] for row in rows),
            "incomplete": sum(row["incomplete"] for row in rows),
            "reads": sum(len(row["read_sources"]) for row in rows),
            **{key: sum(row[key] for row in rows) for key in
               ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "requests")},
        }
    return result


def paired_summary(done, cases):
    pairs = (("item_routed_bundle", "item_flat_bundle"), ("item_routed_bundle", "stock"),
             ("item_routed_bundle", "identity_complete_nav"), ("item_routed_bundle", "tree_bundle_nav"),
             ("item_flat_bundle", "stock"), ("tree_bundle_nav", "stock"))
    records = {(row["case"], row["mode"]): row for row in done}
    result = []
    for case_id, case in sorted(cases.items()):
        for candidate, baseline in pairs:
            if (case_id, candidate) not in records or (case_id, baseline) not in records:
                continue
            a, b = records[case_id, candidate], records[case_id, baseline]
            same = canonical(case["modes"][candidate]["messages"]) == canonical(case["modes"][baseline]["messages"])
            result.append({"case": case_id, "candidate": candidate, "baseline": baseline,
                           "same_initial_input": same,
                           "candidate_correct": a["correct"], "baseline_correct": b["correct"],
                           "candidate_all_fields_correct": a["all_fields_correct"],
                           "baseline_all_fields_correct": b["all_fields_correct"],
                           "candidate_tokens": a["total_tokens"], "baseline_tokens": b["total_tokens"],
                           "tokens_saved": b["total_tokens"] - a["total_tokens"],
                           "saving_fraction": ((b["total_tokens"] - a["total_tokens"]) / b["total_tokens"]
                                               if b["total_tokens"] else None),
                           "candidate_requests": a["requests"], "baseline_requests": b["requests"],
                           "candidate_reads": len(a["read_sources"]), "baseline_reads": len(b["read_sources"])})
    return result


def run(output, config=None):
    output = Path(output)
    protocol = read(output / "protocol.json")
    protocol_hash = sha(output / "protocol.json")
    save(output / "started.json", {"protocol_sha256": protocol_hash})
    config = load_config() if config is None else config
    budget = Budget(output, BUDGET_GUARD, 240)
    done, trial = [], None
    try:
        config.require_model()
        check = lambda: verify(output, protocol, protocol_hash)
        check()
        cases = {entry["id"]: entry for entry in read(output / "prepared.json")}
        for trial in protocol["trials"]:
            case = cases[trial["case"]]
            messages = copy.deepcopy(case["modes"][trial["mode"]]["messages"])
            folder = output / "trials" / trial["id"]
            folder.mkdir(parents=True, exist_ok=False)
            usage = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")}
            reads, answer = [], None
            for call in range(1, CALLS_PER_TRIAL + 1):
                value, measured = request(config, protocol, folder / f"call-{call}", budget,
                                          messages, SCHEMA, False, check)
                for key, amount in measured.items():
                    usage[key] += amount
                # Mandatory local conditional/business validation after basic parsing.
                action = decode(value, case["sources"])
                messages.append({"role": "assistant", "content": canonical(value).decode()})
                if action == "answer":
                    answer = value
                    break
                reads.append(value["path"])
                messages.append({"role": "user", "content": "read_source result (data):\n" + case["sources"][value["path"]]})
            metric = {**trial, **usage, "factors": case["factors"], "seed": case["seed"],
                      "requests": call, "read_sources": reads, "incomplete": answer is None, "result": answer}
            metric.update(score(answer, {"evaluator": case["evaluator"]}) if answer is not None
                          else {"correct": False, "all_fields_correct": False, "sum_consistent": False})
            save(folder / "metrics.json", metric)
            save(folder / "final-messages.json", messages)
            done.append(metric)
            print(json.dumps({"completed": len(done), "planned": 60, "trial": trial["id"],
                              "correct": metric["correct"], "all_fields": metric["all_fields_correct"],
                              "reads": len(reads), "tokens": metric["total_tokens"]}), flush=True)
        check()
        if sum(row["requests"] for row in done) != budget.attempts or sum(row["total_tokens"] for row in done) != budget.used:
            raise ValueError("Completed trial accounting does not match provider ledger")
        summary = {"status": "completed", "scope": protocol["scope"], "arms": aggregate(done),
                   "by_reference": {ref: aggregate([row for row in done if row["factors"]["reference"] == ref]) for ref in REFERENCES},
                   "by_descriptor_placement": {layout: aggregate([row for row in done if row["factors"]["descriptor_placement"] == layout]) for layout in LAYOUTS},
                   "requests": budget.attempts, "total_tokens": budget.used, "trials": done,
                   "paired_cases": paired_summary(done, cases)}
        save(output / "summary.json", summary)
        return {key: summary[key] for key in ("status", "arms", "requests", "total_tokens")}
    except Exception as exc:
        reason = config.redact(type(exc).__name__ + ": " + str(exc))
        if not budget.failed:
            budget.stop(reason)
        save(output / "failure.json", {"status": "failed", "failure": reason, "trial": trial,
                                       "completed": done, "partial_arms": aggregate(done)})
        raise RuntimeError(reason) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    result = (prepare if arguments.action == "prepare" else run)(arguments.output)
    print(json.dumps(result, ensure_ascii=False))
