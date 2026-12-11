"""Independent read-only replay audit of completed/stopped live-pilot ledgers.

No runner or model client is imported. Only a new, explicitly named audit file
may be written. An unfinished run is rejected without a final audit artifact.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import random
import re


ROOT = Path(__file__).resolve().parents[2]
MODES = ("stock", "identity_complete_nav", "tree_bundle_nav", "item_flat_bundle", "item_routed_bundle")
REFERENCES = ("named", "alias", "descriptive")
LAYOUTS = ("together", "split")
PAIRS = (("item_routed_bundle", "item_flat_bundle"), ("item_routed_bundle", "stock"),
         ("item_routed_bundle", "identity_complete_nav"), ("item_routed_bundle", "tree_bundle_nav"),
         ("item_flat_bundle", "stock"), ("tree_bundle_nav", "stock"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def strict(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(_value):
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
        self.count = 0
        self.errors = []

    def equal(self, actual, expected, label):
        self.count += 1
        if actual != expected:
            self.errors.append(label)

    def true(self, value, label):
        self.equal(bool(value), True, label)


def one_record(path, checks):
    values = [strict(line) for line in Path(path).read_text().splitlines()]
    checks.equal(len(values), 1, str(path) + ": one ledger record")
    if len(values) != 1:
        raise ValueError("Unexpected ledger record count: " + str(path))
    return values[0]


def numeric_usage(body):
    usage = body["usage"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage[key]) is not int or usage[key] < 0:
            raise ValueError("Invalid provider usage integer")
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError("Provider usage does not reconcile")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if type(cached) is not int or not 0 <= cached <= usage["prompt_tokens"]:
        raise ValueError("Invalid cached usage")
    return {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"], "cached_tokens": cached}


def action_value(body, sources):
    choices = body["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Not one response choice")
    choice = choices[0]
    message = choice["message"]
    if choice["finish_reason"] != "stop" or message["role"] != "assistant" or message.get("tool_calls"):
        raise ValueError("Invalid schema response envelope")
    if type(message["content"]) is not str:
        raise ValueError("Nontext schema response")
    value = strict(message["content"])
    if type(value) is not dict or set(value) != {"action", "path", "items", "value"}:
        raise ValueError("Action fields do not match contract")
    if type(value["items"]) is not list or len(value["items"]) > 3:
        raise ValueError("Invalid items array")
    for item in value["items"]:
        if type(item) is not dict or set(item) != {"item", "source", "observed_load", "threshold", "high_band", "selected_value"}:
            raise ValueError("Invalid numeric item fields")
        if type(item["item"]) is not int or not 1 <= item["item"] <= 3:
            raise ValueError("Invalid item ordinal")
        if type(item["source"]) is not str or not 1 <= len(item["source"]) <= 300:
            raise ValueError("Invalid item source text")
        for key in ("observed_load", "threshold", "selected_value"):
            if type(item[key]) is not int or not 0 <= item[key] <= 1000000:
                raise ValueError("Invalid numeric field")
        if type(item["high_band"]) is not bool:
            raise ValueError("Invalid band boolean")
    if value["action"] == "read_source":
        if type(value["path"]) is not str or value["path"] not in sources or value["items"] != [] or value["value"] is not None:
            raise ValueError("Invalid read_source action contract")
    elif value["action"] == "answer":
        if value["path"] is not None or len(value["items"]) != 3 or type(value["value"]) is not str or not 1 <= len(value["value"]) <= 300:
            raise ValueError("Invalid answer action contract")
    else:
        raise ValueError("Unknown action")
    return value


def grade(answer, evaluator):
    if answer is None:
        return {"correct": False, "all_fields_correct": False, "sum_consistent": False}
    fields = []
    for index, (item, gold) in enumerate(zip(answer["items"], evaluator["conditions"]), 1):
        fields.append({"item": item["item"] == index, "source": item["source"] == gold["source"],
                       "observed_load": item["observed_load"] == gold["observed_load"],
                       "threshold": item["threshold"] == gold["public_threshold"],
                       "high_band": item["high_band"] == (gold["observed_load"] >= gold["public_threshold"]),
                       "selected_value": item["selected_value"] == gold["selected_value"]})
    match = re.fullmatch(r"total_allocation=(\d+)", answer["value"].strip())
    return {"correct": answer["value"].strip() == evaluator["answer"],
            "all_fields_correct": len(answer["items"]) == 3 and all(all(row.values()) for row in fields),
            "sum_consistent": match is not None and int(match[1]) == sum(row["selected_value"] for row in answer["items"]),
            "field_checks": fields, "answer": answer["value"], "expected": evaluator["answer"]}


def counters():
    return {"requests": 0, "responses": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "cached_tokens": 0, "unknown_cost_responses": []}


def inspect_call(folder, messages, sources, protocol, total, checks):
    request_path = folder / "requests.jsonl"
    if not request_path.exists():
        checks.true((folder / "errors.jsonl").exists(), str(folder) + ": pre-request failure record")
        return None, None, "failure_before_request"
    req = one_record(request_path, checks)
    total["requests"] += 1
    label = str(folder)
    checks.equal(req["request_number"], total["requests"], label + ": global request ordinal")
    payload = req["payload"]
    raw_payload = canonical(payload)
    checks.equal(req["payload_sha256"], digest(raw_payload), label + ": request hash")
    checks.equal(req["serialized_bytes"], len(raw_payload), label + ": request bytes")
    expected = {"model": protocol["model"], "messages": messages, "temperature": 0,
                "stream": False, "enable_thinking": False,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "research_action", "strict": True, "schema": protocol["schema"]}}}
    checks.equal(payload, expected, label + ": full reconstructed payload")
    if not (folder / "responses.jsonl").exists():
        checks.true((folder / "errors.jsonl").exists(), label + ": missing-response error record")
        return None, None, "request_without_response"
    response = one_record(folder / "responses.jsonl", checks)
    total["responses"] += 1
    checks.equal(response["request_number"], total["requests"], label + ": response ordinal")
    raw = response["raw_response"].encode()
    checks.equal(response["raw_response_sha256"], digest(raw), label + ": response hash")
    checks.equal(response["raw_response_bytes"], len(raw), label + ": response bytes")
    try:
        body = strict(response["raw_response"])
        usage = numeric_usage(body)
    except (ValueError, KeyError, TypeError) as exc:
        total["unknown_cost_responses"].append(label)
        return None, None, "unaccountable_response:" + type(exc).__name__
    for key, value in usage.items():
        total[key] += value
    try:
        value = action_value(body, sources)
    except (ValueError, KeyError, TypeError) as exc:
        return None, usage, "invalid_action_response:" + type(exc).__name__
    return value, usage, None


def replay_trial(folder, trial, case, protocol, total, checks):
    messages = copy.deepcopy(case["modes"][trial["mode"]]["messages"])
    call_dirs = sorted(folder.glob("call-*"), key=lambda path: int(path.name.split("-")[-1]))
    checks.equal([path.name for path in call_dirs], [f"call-{i}" for i in range(1, len(call_dirs) + 1)], str(folder) + ": contiguous calls")
    checks.true(len(call_dirs) <= 4, str(folder) + ": maximum four calls")
    usage = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")}
    reads, answer, error = [], None, None
    for call in call_dirs:
        checks.true(error is None and answer is None, str(call) + ": no request after error/answer")
        value, measured, current_error = inspect_call(call, messages, case["sources"], protocol, total, checks)
        if measured is not None:
            for key, amount in measured.items():
                usage[key] += amount
        if current_error is not None:
            error = current_error
            continue
        messages.append({"role": "assistant", "content": canonical(value).decode()})
        if value["action"] == "answer":
            answer = value
        else:
            reads.append(value["path"])
            messages.append({"role": "user", "content": "read_source result (data):\n" + case["sources"][value["path"]]})
    if not (folder / "metrics.json").exists():
        return None, {"trial": trial["id"], "recorded_failure": error, "known_usage": usage,
                      "observed_call_directories": len(call_dirs)}
    checks.equal(error, None, str(folder) + ": completed trial has no protocol failure")
    checks.true(answer is not None or len(call_dirs) == 4, str(folder) + ": completed trial answer/limit")
    metric = {**trial, **usage, "factors": case["factors"], "seed": case["seed"],
              "requests": len(call_dirs), "read_sources": reads, "incomplete": answer is None, "result": answer}
    metric.update(grade(answer, case["evaluator"]))
    checks.equal(read(folder / "metrics.json"), metric, str(folder) + ": independently recomputed metrics")
    checks.equal(read(folder / "final-messages.json"), messages, str(folder) + ": reconstructed final messages")
    return metric, None


def aggregate(metrics):
    output = {}
    for mode in MODES:
        rows = [row for row in metrics if row["mode"] == mode]
        output[mode] = {"n": len(rows), **{key: sum(row[key] for row in rows) for key in
                        ("correct", "all_fields_correct", "sum_consistent", "incomplete")},
                        "reads": sum(len(row["read_sources"]) for row in rows),
                        **{key: sum(row[key] for row in rows) for key in
                           ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "requests")}}
    return output


def paired(metrics, cases):
    by_key = {(row["case"], row["mode"]): row for row in metrics}
    result = []
    for case_id, case in sorted(cases.items()):
        for candidate, baseline in PAIRS:
            if (case_id, candidate) not in by_key or (case_id, baseline) not in by_key:
                continue
            a, b = by_key[case_id, candidate], by_key[case_id, baseline]
            result.append({"case": case_id, "candidate": candidate, "baseline": baseline,
                           "same_initial_input": canonical(case["modes"][candidate]["messages"]) == canonical(case["modes"][baseline]["messages"]),
                           "candidate_correct": a["correct"], "baseline_correct": b["correct"],
                           "candidate_all_fields_correct": a["all_fields_correct"], "baseline_all_fields_correct": b["all_fields_correct"],
                           "candidate_tokens": a["total_tokens"], "baseline_tokens": b["total_tokens"],
                           "tokens_saved": b["total_tokens"] - a["total_tokens"],
                           "saving_fraction": (b["total_tokens"] - a["total_tokens"]) / b["total_tokens"] if b["total_tokens"] else None,
                           "candidate_requests": a["requests"], "baseline_requests": b["requests"],
                           "candidate_reads": len(a["read_sources"]), "baseline_reads": len(b["read_sources"])})
    return result


def check_usage(path, total, stopped, checks):
    usage = read(path)
    expected = {"attempted_requests": total["requests"], "responses": total["responses"],
                "reported_prompt_tokens": total["prompt_tokens"], "reported_completion_tokens": total["completion_tokens"],
                "reported_total_tokens": total["total_tokens"], "reported_cached_tokens": total["cached_tokens"],
                "reported_uncached_prompt_tokens": total["prompt_tokens"] - total["cached_tokens"],
                "failed": stopped, "accounting_complete": not stopped and total["requests"] == total["responses"]}
    for key, value in expected.items():
        checks.equal(usage[key], value, str(path) + ": " + key)
    return usage


def check_freeze(run, protocol, checks):
    checks.equal(read(run / "started.json")["protocol_sha256"], sha(run / "protocol.json"), "started protocol digest")
    for name in ("prepared", "rows"):
        if name + "_sha256" in protocol:
            checks.equal(sha(run / (name + ".json")), protocol[name + "_sha256"], "frozen " + name)
    for name, expected in protocol["source_hashes"].items():
        checks.equal(sha(ROOT / name), expected, "current source: " + name)
        checks.equal(sha(run / "code_snapshot" / name), expected, "source snapshot: " + name)
    for name, expected in protocol.get("upstream_files", {}).items():
        checks.equal(sha(ROOT / name), expected, "upstream artifact: " + name)


def check_prepared(run, protocol, cases, checks):
    previous_paths = [ROOT / path for path in protocol["upstream_files"]
                      if path.endswith("structural-v1/prepared.json")]
    checks.equal(len(previous_paths), 1, "one structural predecessor")
    old_all = read(previous_paths[0])
    old = {row["id"]: row for row in old_all if row["budget"] == 4800
           and row["case"]["factors"]["operation"] == "sum"
           and row["case"]["factors"]["structure"] == "local_sparse"}
    checks.equal(set(cases), set(old), "complete factor-selected case set")
    factors = {(case["factors"]["reference"], case["factors"]["descriptor_placement"], case["seed"]) for case in cases.values()}
    checks.equal(factors, set(itertools.product(REFERENCES, LAYOUTS, (21, 22))), "complete 3 x 2 x 2 subset")
    systems = set()
    for case_id, case in cases.items():
        prior = old[case_id]
        for key in ("evaluator", "question", "factors", "seed"):
            checks.equal(case[key], prior["case"][key], case_id + ": original " + key)
        checks.equal(case["sources"], prior["sources"], case_id + ": original sources")
        expected_answer = "total_allocation=" + str(sum(item["selected_value"] for item in case["evaluator"]["conditions"]))
        checks.equal(case["evaluator"]["answer"], expected_answer, case_id + ": label arithmetic")
        directories = set()
        for mode in MODES:
            arm = case["modes"][mode]
            stats = prior["modes"][mode]["statistics"]
            checks.equal(arm["statistics"], stats, case_id + ": frozen selection " + mode)
            keep = {tuple(position) for position in stats["kept_positions"]}
            visible = []
            for index in sorted(map(int, prior["parts"])):
                for j, part in enumerate(prior["parts"][str(index)]):
                    if (index, j) in keep:
                        checks.true(part["scope"] is not None, case_id + ": selected provenance")
                        for source, _version in part["scope"]["sources"]:
                            checks.true(part["text"] in case["sources"][source], case_id + ": selected original source bytes")
                        visible.append(part["text"])
            directory = stats["navigation"]["content"]
            directories.add(directory)
            expected_user = "Available source directory (data):\n" + directory + "\nVisible observations (data):\n" + "\n".join(visible) + "\nQuestion:\n" + case["question"]
            checks.equal(len(arm["messages"]), 2, case_id + ": two compact initial messages")
            checks.equal(arm["messages"][0]["role"], "system", case_id + ": system role")
            checks.equal(arm["messages"][1], {"role": "user", "content": expected_user}, case_id + ": public-only message " + mode)
            systems.add(arm["messages"][0]["content"])
        checks.equal(len(directories), 1, case_id + ": common directory")
    checks.equal(len(systems), 1, "all arms/cases share identical system instruction")
    rng = random.Random(protocol["random_seed"])
    order = sorted(cases)
    rng.shuffle(order)
    expected_trials = []
    for case_id in order:
        arms = list(MODES)
        rng.shuffle(arms)
        expected_trials.extend({"id": f"{case_id}--r1--{mode}", "case": case_id, "mode": mode, "repeat": 1} for mode in arms)
    checks.equal(protocol["trials"], expected_trials, "fixed interleaved single-repeat plan")


def audit_probe(probe, checks):
    protocol, prepared, summary = (read(probe / name) for name in ("protocol.json", "prepared.json", "summary.json"))
    check_freeze(probe, protocol, checks)
    total = counters()
    messages = copy.deepcopy(prepared["messages"])
    stages = []
    answer = None
    for ordinal, expected_action in enumerate(("read_source", "answer"), 1):
        value, usage, error = inspect_call(probe / f"call-{ordinal}", messages, prepared["sources"], protocol, total, checks)
        checks.equal(error, None, "probe valid response " + str(ordinal))
        if value is None:
            raise ValueError("Passed probe contains an invalid action")
        checks.equal(value["action"], expected_action, "probe read then answer")
        stages.append({"stage": expected_action, "result": value, "usage": usage})
        messages.append({"role": "assistant", "content": canonical(value).decode()})
        if expected_action == "read_source":
            messages.append({"role": "user", "content": "read_source result (data):\n" + prepared["sources"][value["path"]]})
        else:
            answer = value
    grades = grade(answer, prepared["expected"]["evaluator"])
    checks.true(all(grades[key] for key in ("correct", "all_fields_correct", "sum_consistent")), "probe numeric/source gate")
    checks.equal(summary, {"status": "completed", "gate_passed": True, "requests": 2,
                           "total_tokens": total["total_tokens"], "checks": grades, "stages": stages}, "probe independent summary")
    checks.equal(read(probe / "final-messages.json"), messages, "probe final messages")
    check_usage(probe / "usage.json", total, False, checks)
    return {key: value for key, value in total.items() if key != "unknown_cost_responses"}


def audit(run):
    run = Path(run)
    completed, stopped = (run / "summary.json").exists(), (run / "failure.json").exists()
    if not completed and not stopped:
        raise RuntimeError("Run has no terminal summary/failure; no final audit is allowed while it is running")
    if completed and stopped:
        raise RuntimeError("Both completed and failed terminal records exist")
    checks = Checks()
    protocol = read(run / "protocol.json")
    check_freeze(run, protocol, checks)
    cases = {row["id"]: row for row in read(run / "prepared.json")}
    checks.equal(len(cases), 12, "twelve pilot cases")
    checks.equal(len(protocol["trials"]), 60, "sixty single-repeat trials")
    checks.equal(protocol["modes"], list(MODES), "five predefined arms")
    check_prepared(run, protocol, cases, checks)
    total, metrics, partials, started = counters(), [], [], []
    missing_seen = False
    for trial in protocol["trials"]:
        folder = run / "trials" / trial["id"]
        if not folder.exists():
            missing_seen = True
            continue
        checks.true(not missing_seen, trial["id"] + ": no skipped planned trial")
        started.append(trial["id"])
        metric, partial = replay_trial(folder, trial, cases[trial["case"]], protocol, total, checks)
        if metric is not None:
            checks.true(not partials, trial["id"] + ": no trial after stopped trial")
            metrics.append(metric)
        else:
            partials.append(partial)
    actual_dirs = sorted(path.name for path in (run / "trials").iterdir() if path.is_dir()) if (run / "trials").exists() else []
    checks.equal(actual_dirs, sorted(started), "no unplanned trial directories")
    arms = aggregate(metrics)
    usage = check_usage(run / "usage.json", total, stopped, checks)
    checks.equal(usage["budget_guard"], 400000, "fixed pilot token guard")
    checks.equal(usage["max_requests"], 240, "fixed pilot request guard")
    checks.true(total["requests"] <= 240, "request limit")
    if completed:
        checks.equal(len(metrics), 60, "all planned trials completed")
        checks.equal(partials, [], "no incomplete stopped trial")
        summary = read(run / "summary.json")
        expected = {"status": "completed", "scope": protocol["scope"], "arms": arms,
                    "by_reference": {ref: aggregate([row for row in metrics if row["factors"]["reference"] == ref]) for ref in REFERENCES},
                    "by_descriptor_placement": {layout: aggregate([row for row in metrics if row["factors"]["descriptor_placement"] == layout]) for layout in LAYOUTS},
                    "requests": total["requests"], "total_tokens": total["total_tokens"], "trials": metrics,
                    "paired_cases": paired(metrics, cases)}
        checks.equal(summary, expected, "independent completed summary and paired comparisons")
    else:
        failure = read(run / "failure.json")
        checks.equal(failure["status"], "failed", "failed terminal status")
        checks.equal(failure["completed"], metrics, "completed prefix in failed run")
        checks.equal(failure["partial_arms"], arms, "partial arm accounting")
        checks.true(len(partials) <= 1, "at most one stopped trial")
        if partials:
            checks.equal(failure["trial"]["id"], partials[-1]["trial"], "failed trial identification")
    probe_paths = [ROOT / name for name in protocol["upstream_files"] if name.endswith("/summary.json") and "protocol-probe" in name]
    checks.equal(len(probe_paths), 1, "one separately accounted protocol probe")
    probe_cost = audit_probe(probe_paths[0].parent, checks)
    completed_tokens = sum(row["total_tokens"] for row in metrics)
    return {"status": ("passed_completed_run" if completed else "passed_stopped_run") if not checks.errors else "failed",
            "checks": checks.count, "errors": checks.errors, "run_state": "completed" if completed else "stopped",
            "completed_trials": len(metrics), "started_trials": len(started), "provider_ledger": total,
            "completed_trial_tokens": completed_tokens,
            "stopped_or_uncommitted_response_tokens": total["total_tokens"] - completed_tokens,
            "partial_trials": partials, "arms": arms, "probe_ledger_separate": probe_cost,
            "total_reported_tokens_including_probe": total["total_tokens"] + probe_cost["total_tokens"],
            "scope": "Offline evidence audit; no new model requests. Passed stopped audit is not experiment completion. Unknown-cost responses remain explicit."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError("Refusing to replace existing audit output")
    result = audit(arguments.run)
    with arguments.output.open("xb") as handle:
        handle.write(canonical(result) + b"\n")
    print(json.dumps({key: result[key] for key in ("status", "checks", "completed_trials", "provider_ledger", "errors")}, ensure_ascii=False))
    if result["status"] == "failed":
        raise SystemExit(1)
