"""Independent frozen-input and wire replay audit; no model client is imported.

Citation coverage is a separate experimental metric, not a substitute for
answer correctness. Only an explicitly named new audit artifact is written.
"""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal
import hashlib
import itertools
import json
from pathlib import Path
import random
import re


ROOT = Path(__file__).resolve().parents[2]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def strict(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise ValueError("Nonfinite JSON number")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def read(path):
    return strict(Path(path).read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


class Checks:
    def __init__(self):
        self.count, self.errors = 0, []

    def equal(self, actual, expected, label):
        self.count += 1
        if actual != expected:
            self.errors.append(label)

    def true(self, value, label):
        self.equal(bool(value), True, label)


def schema_check(value, schema):
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        matches = {"object": type(value) is dict, "array": type(value) is list, "string": type(value) is str,
                   "integer": type(value) is int, "number": type(value) in (int, float),
                   "null": value is None, "boolean": type(value) is bool}
        if not any(matches[kind] for kind in kinds):
            raise ValueError("Schema type violation")
    if "const" in schema and value != schema["const"]:
        raise ValueError("Schema const violation")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("Schema enum violation")
    if type(value) is dict:
        properties = schema.get("properties", {})
        if not set(schema.get("required", [])) <= set(value):
            raise ValueError("Schema required fields missing")
        if schema.get("additionalProperties") is False and not set(value) <= set(properties):
            raise ValueError("Schema extra fields")
        for key in set(properties) & set(value):
            schema_check(value[key], properties[key])
    elif type(value) is list:
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", float("inf")):
            raise ValueError("Schema array length violation")
        if "items" in schema:
            for item in value:
                schema_check(item, schema["items"])
    elif type(value) is str:
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", float("inf")):
            raise ValueError("Schema text length violation")
    elif type(value) in (int, float):
        if not schema.get("minimum", -float("inf")) <= value <= schema.get("maximum", float("inf")):
            raise ValueError("Schema number range violation")
    if "if" in schema:
        try:
            schema_check(value, schema["if"])
            branch = "then"
        except ValueError:
            branch = "else"
        if branch in schema:
            schema_check(value, schema[branch])


def render(public, ids):
    keep = set(ids)
    return "".join(f"[id={node['id']} source={node['source']} parent={node['parent'] or '-'} "
                   f"refs={','.join(node['refs']) or '-'}]\n{node['text']}\n\n"
                   for node in public["nodes"] if node["id"] in keep)


def public_sources(public):
    paths = sorted({node["source"] for node in public["nodes"]})
    return {path: {"ids": [node["id"] for node in public["nodes"] if node["source"] == path],
                   "text": render(public, [node["id"] for node in public["nodes"] if node["source"] == path])}
            for path in paths}


def value_grade(actual, expected, kind):
    if kind == "text":
        return actual.strip().casefold() == expected.strip().casefold()
    if kind != "number":
        raise ValueError("Unsupported declared scoring type")
    pattern = r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?"
    if re.fullmatch(pattern, expected.strip()) is None:
        raise ValueError("Invalid explicit numeric gold")
    return re.fullmatch(pattern, actual.strip()) is not None and Decimal(actual.strip()) == Decimal(expected.strip())


def grade(answer, evaluator, visible):
    expected = evaluator["answers"]
    kinds = evaluator.get("answer_types", {})
    actual = {} if answer is None else {item["target"]: item["value"] for item in answer["answers"]}
    checks = {target: target in actual and value_grade(actual[target], value, kinds.get(target, "text")) for target, value in expected.items()}
    cited = set() if answer is None else {node for item in answer["answers"] for node in item["evidence_ids"]}
    required = set(evaluator["required_ids"])
    return {"correct": set(actual) == set(expected) and all(checks.values()), "target_checks": checks,
            "actual_answers": actual, "expected_answers": expected,
            "evidence_complete": required <= cited, "visible_complete": required <= set(visible),
            "required_count": len(required), "required_cited": len(required & cited), "required_visible": len(required & set(visible))}


def counters():
    return {"requests": 0, "responses": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "cached_tokens": 0, "unknown_cost_responses": []}


def one(path, checks):
    records = [strict(line) for line in Path(path).read_text().splitlines()]
    checks.equal(len(records), 1, str(path) + ": exactly one ledger record")
    if len(records) != 1:
        raise ValueError("Ledger count mismatch: " + str(path))
    return records[0]


def inspect_call(folder, messages, sources, ids, seen, protocol, total, checks):
    label = str(folder)
    if not (folder / "requests.jsonl").exists():
        checks.true((folder / "errors.jsonl").exists(), label + ": pre-request error record")
        return None, None, "before_request_failure"
    req = one(folder / "requests.jsonl", checks)
    total["requests"] += 1
    raw = canonical(req["payload"])
    checks.equal(req["request_number"], total["requests"], label + ": global request ordinal")
    checks.equal(req["payload_sha256"], digest(raw), label + ": request hash")
    checks.equal(req["serialized_bytes"], len(raw), label + ": request byte count")
    payload = {"model": protocol["model"], "messages": messages, "temperature": 0, "stream": False, "enable_thinking": False,
               "response_format": {"type": "json_schema", "json_schema": {"name": "research_action", "strict": True, "schema": protocol["schema"]}}}
    checks.equal(req["payload"], payload, label + ": fully reconstructed API payload")
    if not (folder / "responses.jsonl").exists():
        checks.true((folder / "errors.jsonl").exists(), label + ": missing-response error record")
        return None, None, "request_without_response"
    response = one(folder / "responses.jsonl", checks)
    total["responses"] += 1
    raw = response["raw_response"].encode()
    checks.equal(response["request_number"], total["requests"], label + ": response ordinal")
    checks.equal(response["raw_response_sha256"], digest(raw), label + ": response hash")
    checks.equal(response["raw_response_bytes"], len(raw), label + ": response byte count")
    try:
        body = strict(response["raw_response"])
        usage = body["usage"]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if type(usage[key]) is not int or usage[key] < 0:
                raise ValueError("Invalid usage integer")
        if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
            raise ValueError("Usage sum mismatch")
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if type(cached) is not int or not 0 <= cached <= usage["prompt_tokens"]:
            raise ValueError("Invalid cached usage")
        measured = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        measured["cached_tokens"] = cached
    except (KeyError, TypeError, ValueError):
        total["unknown_cost_responses"].append(label)
        return None, None, "response_without_valid_usage"
    for key, amount in measured.items():
        total[key] += amount
    try:
        choices = body["choices"]
        if type(choices) is not list or len(choices) != 1:
            raise ValueError("Expected one response choice")
        choice = choices[0]
        msg = choice["message"]
        if choice["finish_reason"] != "stop" or msg["role"] != "assistant" or msg.get("tool_calls") or type(msg["content"]) is not str:
            raise ValueError("Wrong structured response envelope")
        value = strict(msg["content"])
        schema_check(value, protocol["schema"])
        if value["action"] == "read_source":
            if value["path"] not in sources or value["answers"]:
                raise ValueError("Invalid read action")
        elif value["action"] == "answer":
            if value["path"] is not None or not value["answers"]:
                raise ValueError("Invalid answer action")
            targets = []
            for item in value["answers"]:
                if not item["target"].strip() or not item["value"].strip():
                    raise ValueError("Blank target or value")
                targets.append(item["target"])
                cites = item["evidence_ids"]
                if not cites or len(set(cites)) != len(cites) or not set(cites) <= ids or not set(cites) <= seen:
                    raise ValueError("Invalid, unknown or unseen citation")
            if len(set(targets)) != len(targets):
                raise ValueError("Repeated targets")
        else:
            raise ValueError("Unknown action")
    except (KeyError, TypeError, ValueError) as exc:
        return None, measured, "invalid_response:" + type(exc).__name__
    return value, measured, None


def replay(folder, trial, entry, protocol, total, checks):
    arm = entry["modes"][trial["mode"]]
    messages = copy.deepcopy(arm["messages"])
    seen = set(arm["selection"]["selected_ids"])
    ids = {node["id"] for node in entry["public"]["nodes"]}
    reads, answer, error = [], None, None
    measured = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")}
    calls = sorted(folder.glob("call-*"), key=lambda path: int(path.name.split("-")[-1]))
    checks.equal([path.name for path in calls], [f"call-{i}" for i in range(1, len(calls) + 1)], str(folder) + ": contiguous calls")
    checks.true(len(calls) <= protocol["max_calls"], str(folder) + ": call limit")
    for ordinal, call in enumerate(calls, 1):
        checks.true(error is None and answer is None, str(call) + ": no retry after terminal action/error")
        value, usage, call_error = inspect_call(call, messages, entry["sources"], ids, seen, protocol, total, checks)
        if usage is not None:
            for key, amount in usage.items():
                measured[key] += amount
        if call_error is not None:
            error = call_error
            continue
        if protocol["kind"] == "probe" and value["action"] != ("read_source" if ordinal == 1 else "answer"):
            error = "probe_requires_read_then_answer"
            continue
        messages.append({"role": "assistant", "content": canonical(value).decode()})
        if value["action"] == "answer":
            answer = value
        else:
            reads.append(value["path"])
            source = entry["sources"][value["path"]]
            seen.update(source["ids"])
            messages.append({"role": "user", "content": "read_source result (data):\n" + source["text"]})
    if not (folder / "metrics.json").exists():
        return None, {"trial": trial["id"], "failure_kind": error, "known_usage": measured, "observed_calls": len(calls)}
    checks.equal(error, None, str(folder) + ": complete trial has no action error")
    checks.true(answer is not None or len(calls) == protocol["max_calls"], str(folder) + ": answer or call limit")
    metric = {**trial, **measured, **grade(answer, entry["evaluator"], seen),
              **{key: entry[key] for key in ("case_id", "state", "domain", "layout", "seed")},
              "requests": len(calls), "read_sources": reads, "visible_ids": sorted(seen), "incomplete": answer is None, "result": answer}
    checks.equal(read(folder / "metrics.json"), metric, str(folder) + ": independent value/citation scores and usage")
    checks.equal(read(folder / "final-messages.json"), messages, str(folder) + ": reconstructed final conversation")
    return metric, None


def aggregate(metrics, arms):
    result = {}
    for mode in arms:
        rows = [row for row in metrics if row["mode"] == mode]
        result[mode] = {"n": len(rows), **{key: sum(row[key] for row in rows) for key in
                        ("correct", "evidence_complete", "visible_complete", "incomplete", "requests", "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")},
                        "reads": sum(len(row["read_sources"]) for row in rows)}
    return result


def paired(metrics, entries, arms):
    by_key = {(row["entry"], row["mode"]): row for row in metrics}
    output = []
    for entry_id, entry in sorted(entries.items()):
        for index, candidate in enumerate(arms):
            for baseline in arms[:index]:
                if (entry_id, candidate) not in by_key or (entry_id, baseline) not in by_key:
                    continue
                a, b = by_key[entry_id, candidate], by_key[entry_id, baseline]
                output.append({"entry": entry_id, "candidate": candidate, "baseline": baseline,
                               "same_initial_input": canonical(entry["modes"][candidate]["messages"]) == canonical(entry["modes"][baseline]["messages"]),
                               "candidate_correct": a["correct"], "baseline_correct": b["correct"],
                               "candidate_tokens": a["total_tokens"], "baseline_tokens": b["total_tokens"],
                               "tokens_saved": b["total_tokens"] - a["total_tokens"],
                               "candidate_reads": len(a["read_sources"]), "baseline_reads": len(b["read_sources"])})
    return output


def verify_freeze(run, protocol, stopped, failure_reason, checks):
    checks.equal(read(run / "started.json")["protocol_sha256"], sha(run / "protocol.json"), "started protocol hash")
    checks.equal(sha(run / "prepared.json"), protocol["prepared_sha256"], "prepared hash")
    current_drift = []
    for name, expected in protocol["source_hashes"].items():
        checks.equal(sha(run / "code_snapshot" / name), expected, "frozen source snapshot: " + name)
        actual = sha(ROOT / name)
        if actual != expected:
            current_drift.append(name)
        if not (stopped and name in failure_reason and actual != expected):
            checks.equal(actual, expected, "current source: " + name)
    for name, expected in protocol["upstream_files"].items():
        actual = sha(Path(name))
        if not (stopped and name in failure_reason and actual != expected):
            checks.equal(actual, expected, "upstream artifact: " + name)
    return current_drift


def verify_inputs(run, protocol, entries, checks):
    systems = set()
    for entry_id, entry in entries.items():
        public = entry["public"]
        ids = [node["id"] for node in public["nodes"]]
        checks.equal(len(ids), len(set(ids)), entry_id + ": unique current node IDs")
        checks.true(set(entry["evaluator"]["required_ids"]) <= set(ids), entry_id + ": required IDs exist")
        checks.equal(entry["sources"], public_sources(public), entry_id + ": complete original source texts")
        directory = "\n".join(sorted(entry["sources"]))
        for mode in protocol["arms"]:
            arm = entry["modes"][mode]
            selection = arm["selection"]
            checks.true(set(selection["selected_ids"]) <= set(ids), entry_id + ": selected IDs exist")
            raw = render(public, selection["selected_ids"])
            checks.equal(selection["rendered"], raw, entry_id + ": selected raw evidence " + mode)
            checks.equal(selection["charged_bytes"], len(raw.encode()), entry_id + ": byte charge " + mode)
            expected = "Available source paths (data):\n" + directory + "\nVisible current observations (data):\n" + raw + "\nQuestion:\n" + public["question"]
            checks.equal(len(arm["messages"]), 2, entry_id + ": compact two-message input")
            checks.equal(arm["messages"][1], {"role": "user", "content": expected}, entry_id + ": public-only user input " + mode)
            checks.equal(arm["messages"][0]["role"], "system", entry_id + ": system role")
            systems.add(arm["messages"][0]["content"])
    checks.equal(len(systems), 1, "common system prompt across all arms")
    if protocol["kind"] == "probe":
        checks.equal(len(entries), 1, "single protocol probe")
        return {"offline_cases_checked": 0, "fresh_source_documents_checked": 0}
    old_paths = [Path(name) for name in protocol["upstream_files"] if Path(name).name == "prepared.json"]
    checks.equal(len(old_paths), 1, "one offline prepared predecessor")
    offline = old_paths[0].parent
    old_all = read(old_paths[0])
    old = {(row["case_id"], row["state"]): row for row in old_all if row["structure"] == "local_sparse"
           and row["state"] in ("initial", "parent_changed") and row["budget"] == protocol["selection"]["budget"]}
    checks.equal({(entry["case_id"], entry["state"]) for entry in entries.values()}, set(old), "complete factor-defined subset")
    domains = sorted({row["domain"] for row in old.values()})
    layouts = sorted({row["layout"] for row in old.values()})
    seeds = sorted({row["seed"] for row in old.values()})
    checks.equal((len(domains), len(layouts), len(seeds), len(entries)), (3, 2, 2, 24), "3 x 2 x 2 x 2 factor counts")
    checks.equal({(row["domain"], row["layout"], row["seed"], row["state"]) for row in old.values()},
                 set(itertools.product(domains, layouts, seeds, ("initial", "parent_changed"))), "all factor cells included")
    fixtures = {case["id"]: case for case in read(offline / "fixtures.json")}
    freshness = {(row["case_id"], row["state"]): row for row in read(offline / "freshness.json")}
    documents = 0
    for entry in entries.values():
        key = entry["case_id"], entry["state"]
        previous = old[key]
        for name in ("case_id", "state", "domain", "layout", "seed", "structure", "budget", "public", "evaluator"):
            checks.equal(entry[name], previous[name], entry["id"] + ": offline " + name)
        checks.equal(entry["public"], fixtures[key[0]]["snapshots"][key[1]], entry["id"] + ": fixture current public snapshot")
        checks.equal(entry["evaluator"], fixtures[key[0]]["evaluator"][key[1]], entry["id"] + ": fixture scoring labels")
        for mode in protocol["arms"]:
            checks.equal(entry["modes"][mode]["selection"], previous["modes"][mode], entry["id"] + ": frozen selector " + mode)
        trace = freshness[key]["sources"]
        checks.equal({source["source"] for source in trace}, set(entry["sources"]), entry["id"] + ": freshness source set")
        for source in trace:
            current = offline / "workspaces" / key[0] / key[1] / source["source"]
            initial = offline / "workspaces" / key[0] / "initial" / source["source"]
            current_hash, initial_hash = sha(current), sha(initial)
            checks.equal(source["content_sha256"], current_hash, entry["id"] + ": current Concord observation content hash")
            checks.equal(source["version"], current_hash, entry["id"] + ": current Concord version")
            checks.equal(source["before"]["content_sha256"], initial_hash, entry["id"] + ": initial observation content hash")
            checks.equal(source["before"]["version"], initial_hash, entry["id"] + ": initial observation version")
            checks.equal(source["changed"], current_hash != initial_hash, entry["id"] + ": source-change flag")
            checks.equal(read(current), [node for node in entry["public"]["nodes"] if node["source"] == source["source"]], entry["id"] + ": source JSON reconstructs current nodes")
            documents += 1
    rng = random.Random(protocol["random_seed"])
    order = sorted(entries)
    rng.shuffle(order)
    trials = []
    for entry_id in order:
        arms = list(protocol["arms"])
        rng.shuffle(arms)
        trials.extend({"id": f"{entry_id}--{mode}", "entry": entry_id, "mode": mode, "repeat": 1} for mode in arms)
    checks.equal(protocol["trials"], trials, "fixed single-repeat interleaved trial order")
    return {"offline_cases_checked": len(entries), "fresh_source_documents_checked": documents}


def audit(run, include_probe=True):
    run = Path(run)
    completed, stopped = (run / "summary.json").exists(), (run / "failure.json").exists()
    if not completed and not stopped:
        raise RuntimeError("Run has no terminal summary/failure; no final audit while running")
    if completed and stopped:
        raise RuntimeError("Conflicting completed and stopped terminal records")
    checks = Checks()
    protocol = read(run / "protocol.json")
    failure = read(run / "failure.json") if stopped else None
    drift = verify_freeze(run, protocol, stopped, "" if failure is None else failure["failure"], checks)
    entries = {row["id"]: row for row in read(run / "prepared.json")}
    input_results = verify_inputs(run, protocol, entries, checks)
    expected_limits = (2, 2, 50000, 1) if protocol["kind"] == "probe" else (3, 288, 600000, 96)
    checks.equal((protocol["max_calls"], protocol["max_requests"], protocol["budget_guard"], len(protocol["trials"])), expected_limits, "fixed run design")
    metrics, partials, started, total = [], [], [], counters()
    missing = False
    for trial in protocol["trials"]:
        folder = run / "trials" / trial["id"]
        if not folder.exists():
            missing = True
            continue
        checks.true(not missing and not partials, trial["id"] + ": contiguous started prefix without retry")
        started.append(trial["id"])
        metric, partial = replay(folder, trial, entries[trial["entry"]], protocol, total, checks)
        if metric is not None:
            metrics.append(metric)
        else:
            partials.append(partial)
    actual = sorted(path.name for path in (run / "trials").iterdir() if path.is_dir()) if (run / "trials").exists() else []
    checks.equal(actual, sorted(started), "no unplanned trial directories")
    usage = read(run / "usage.json")
    expected_usage = {"attempted_requests": total["requests"], "responses": total["responses"],
                      "reported_prompt_tokens": total["prompt_tokens"], "reported_completion_tokens": total["completion_tokens"],
                      "reported_total_tokens": total["total_tokens"], "reported_cached_tokens": total["cached_tokens"],
                      "reported_uncached_prompt_tokens": total["prompt_tokens"] - total["cached_tokens"],
                      "budget_guard": protocol["budget_guard"], "max_requests": protocol["max_requests"],
                      "failed": stopped, "accounting_complete": not stopped and total["requests"] == total["responses"]}
    for key, value in expected_usage.items():
        checks.equal(usage[key], value, "usage ledger " + key)
    checks.true(total["requests"] <= protocol["max_requests"], "total request limit")
    arms = aggregate(metrics, protocol["arms"])
    if completed:
        checks.equal(len(metrics), len(protocol["trials"]), "all trials completed")
        checks.equal(partials, [], "no incomplete protocol trial")
        expected_summary = {"status": "completed", "kind": protocol["kind"], "scope": protocol["scope"],
                            "requests": total["requests"], "total_tokens": total["total_tokens"], "arms": arms,
                            "trials": metrics, "paired_cases": paired(metrics, entries, protocol["arms"])}
        if protocol["kind"] == "probe":
            expected_summary["gate_passed"] = True
            checks.true(len(metrics) == 1 and metrics[0]["correct"] and metrics[0]["evidence_complete"] and metrics[0]["requests"] == 2, "probe answer and citation gate")
        else:
            expected_summary["by_state"] = {state: aggregate([row for row in metrics if row["state"] == state], protocol["arms"]) for state in ("initial", "parent_changed")}
            expected_summary["by_domain"] = {domain: aggregate([row for row in metrics if row["domain"] == domain], protocol["arms"]) for domain in sorted({row["domain"] for row in metrics})}
            expected_summary["by_layout"] = {layout: aggregate([row for row in metrics if row["layout"] == layout], protocol["arms"]) for layout in sorted({row["layout"] for row in metrics})}
        checks.equal(read(run / "summary.json"), expected_summary, "independent summary, group scores and paired comparisons")
    else:
        checks.equal(failure["status"], "failed", "stopped status")
        checks.equal(failure["completed"], metrics, "stopped completed prefix")
        checks.equal(failure["partial_arms"], arms, "stopped arm accounting")
        checks.true(len(partials) <= 1, "one stopped trial at most")
        if partials:
            checks.equal(failure["trial"]["id"], partials[-1]["trial"], "stopped trial identity")
    result = {"status": ("passed_completed_run" if completed else "passed_stopped_run") if not checks.errors else "failed",
              "checks": checks.count, "errors": checks.errors, "kind": protocol["kind"],
              "run_state": "completed" if completed else "stopped", "completed_trials": len(metrics),
              "started_trials": len(started), "provider_ledger": total, "partial_trials": partials, "arms": arms,
              "known_stopped_or_uncommitted_tokens": total["total_tokens"] - sum(row["total_tokens"] for row in metrics),
              "current_source_drift": drift, **input_results,
              "interpretation": "Specified evidence coverage is not answer correctness. This is a ledger/score replay, not another model run or independent semantic adjudication."}
    if include_probe and protocol["kind"] == "pilot":
        paths = [Path(name).parent for name in protocol["upstream_files"] if Path(name).name == "summary.json" and "probe" in str(Path(name).parent)]
        checks.equal(len(paths), 1, "one separate generic protocol probe")
        if len(paths) == 1:
            probe = audit(paths[0], include_probe=False)
            result["probe_audit"] = probe
            checks.true(probe["status"] == "passed_completed_run", "separate probe audit passes")
            result["total_reported_tokens_including_probe"] = total["total_tokens"] + probe["provider_ledger"]["total_tokens"]
        result["checks"] = checks.count
        result["errors"] = checks.errors
        if checks.errors:
            result["status"] = "failed"
    result["auditor_sha256"] = sha(__file__)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError("Refusing to replace existing audit artifact")
    result = audit(arguments.run)
    with arguments.output.open("xb") as handle:
        handle.write(canonical(result) + b"\n")
    print(json.dumps({key: result[key] for key in ("status", "checks", "completed_trials", "provider_ledger", "errors")}, ensure_ascii=False))
    if result["status"] == "failed":
        raise SystemExit(1)
