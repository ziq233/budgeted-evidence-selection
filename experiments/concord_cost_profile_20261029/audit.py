"""Profile existing logs without model calls, answer use, or replayed decisions.

The residual is an optimistic ceiling for removing ALL work outside recorded
response intervals, not a measured duration of Concord or query validation.
Response intervals include network/provider time and transport bookkeeping.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = (
    "concord-migration-contract-20261013",
    "concord-tree-native-v2-20261023",
    "concord-demand-three-arm-20261023",
    "concord-holdout-short-20261023",
    "concord-dynamic-new-20261023",
    "concord-query-refresh-closed-20261024",
    "concord-refine-fresh-20261025",
    "concord-tree-retention-fresh-20261025",
    "concord-tree-retention-remaining-20261025",
)
SOURCE_FILES = (
    "experiments/concord_migration/transport.py",
    "experiments/concord_query_refresh/pilot.py",
    "experiments/concord_query_refresh/views.py",
    "experiments/concord_cost_profile_20261029/audit.py",
    "runs/concord-read-contract-20261026-v3/summary.json",
    "runs/concord-longflow-shadow-20261026-v2/summary.json",
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def seconds(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("Missing, negative or non-finite timing")
    return value


def save(path, value):
    path.write_bytes(canonical(value) + b"\n")


def aggregate(trials):
    timed = [t for t in trials if t["has_task_timer"]]
    total = sum(t["task_seconds"] for t in timed)
    response = sum(t["response_interval_seconds"] for t in timed)
    refresh_rows = [t for t in timed if t["refresh_seconds"] is not None]
    refresh = sum(t["refresh_seconds"] for t in refresh_rows)
    refresh_total = sum(t["task_seconds"] for t in refresh_rows)
    return {
        "trial_records": len(trials), "timed_trials": len(timed),
        "missing_task_timer_trials": len(trials)-len(timed),
        "response_records": sum(t["responses"] for t in trials),
        "historical_tokens": sum(t["historical_tokens"] for t in trials),
        "task_seconds": total, "response_interval_seconds": response,
        "all_residual_seconds": total-response,
        "all_residual_optimistic_reduction_pct": 100*(total-response)/total if total else None,
        "explicit_refresh_timed_trials": len(refresh_rows),
        "explicit_refresh_seconds": refresh,
        "explicit_refresh_reduction_ceiling_pct": 100*refresh/refresh_total if refresh_total else None,
        "issued_read_calls": sum(t["issued_read_calls"] for t in trials),
        "repeated_read_call_signatures": sum(t["repeated_read_call_signatures"] for t in trials),
    }


def audit(output):
    output.mkdir(parents=True, exist_ok=False)
    paths = {ROOT/p for p in SOURCE_FILES}
    for name in RUNS:
        base = ROOT/"runs"/name
        paths.update([base/"protocol.json", base/"usage.json"])
        for child in (base/"trials").iterdir():
            if child.is_dir():
                paths.update(p for p in child.iterdir() if p.name in
                             ("metrics.json", "requests.jsonl", "responses.jsonl"))
    manifest = {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}
    protocol = {
        "schema": "historical-native-timing-audit-v1", "runs": RUNS,
        "selection": "All main full-run batches in the existing Concord comparison sequence, including both retained-tree batches and failed trial records. No selection by timing or answer.",
        "source_sha256": manifest, "new_model_calls": 0, "new_paid_tokens": 0,
        "metrics": "Use perf_counter elapsed_seconds as recorded; subtract serial non-streaming response intervals only within the same trial. No inter-arm speed or causal accuracy claim.",
        "missing_data": "Untimed/unfinished records retained in token and request accounting, excluded from ratio denominators with counts explicit. No invented zero durations.",
        "answer_use": "No gold, answer or grader field used in any calculation; no model inputs constructed.",
    }
    save(output/"protocol.json", protocol)
    trials = []
    batches = {}
    for name in RUNS:
        base = ROOT/"runs"/name
        batch = []
        for folder in sorted((base/"trials").iterdir()):
            if not folder.is_dir() or not (folder/"responses.jsonl").exists():
                continue
            requests, responses = rows(folder/"requests.jsonl"), rows(folder/"responses.jsonl")
            if len(requests) != len(responses):
                raise ValueError("Unmatched requests in " + str(folder))
            timings, tokens, signatures = [], 0, Counter()
            for request, response in zip(requests, responses):
                if hashlib.sha256(canonical(request["payload"])).hexdigest() != request["payload_sha256"]:
                    raise ValueError("Request payload hash mismatch")
                if hashlib.sha256(response["raw_response"].encode()).hexdigest() != response["raw_response_sha256"]:
                    raise ValueError("Response hash mismatch")
                if json.loads(response["raw_response"]) != response["response"]:
                    raise ValueError("Response parse mismatch")
                timings.append(seconds(response["elapsed_seconds"]))
                body = response["response"]
                usage = body["usage"]
                if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                    raise ValueError("Token accounting mismatch")
                tokens += usage["total_tokens"]
                for call in body["choices"][0]["message"].get("tool_calls", []):
                    function = call["function"]
                    if function["name"] in ("grep", "read_file", "glob"):
                        args = json.loads(function["arguments"])
                        signatures[hashlib.sha256(canonical([function["name"], args])).hexdigest()] += 1
            metrics = read(folder/"metrics.json") if (folder/"metrics.json").exists() else None
            total = seconds(metrics["elapsed_seconds"]) if metrics is not None else None
            if metrics is not None and tokens != metrics["total_tokens"]:
                raise ValueError("Metric/response token mismatch")
            if total is not None and sum(timings) > total:
                raise ValueError("Response intervals exceed task timer")
            row = {
                "batch": name, "trial": folder.name,
                "arm": metrics.get("mode", metrics.get("policy")) if metrics else "unfinished",
                "condition": metrics.get("condition") if metrics else None,
                "has_task_timer": total is not None, "task_seconds": total,
                "response_interval_seconds": sum(timings),
                "refresh_seconds": seconds(metrics["refresh_seconds"]) if metrics and "refresh_seconds" in metrics else None,
                "responses": len(responses), "historical_tokens": tokens,
                "issued_read_calls": sum(signatures.values()),
                "repeated_read_call_signatures": sum(n-1 for n in signatures.values()),
                "stop_reason": metrics.get("stop_reason") if metrics else None,
            }
            batch.append(row)
            trials.append(row)
        usage = read(base/"usage.json")
        if sum(t["responses"] for t in batch) != usage["responses"] or sum(t["historical_tokens"] for t in batch) != usage["reported_total_tokens"]:
            raise ValueError("Batch ledger does not reconcile: " + name)
        batches[name] = {"all": aggregate(batch), "arms": {
            arm: aggregate([r for r in batch if r["arm"] == arm])
            for arm in sorted({r["arm"] for r in batch})}}
    native = [t for t in trials if t["arm"] in ("stock", "block_context")]
    are = read(ROOT/"runs/concord-read-contract-20261026-v3/summary.json")
    report = {
        "status": "passed", "new_model_calls": 0, "new_paid_tokens": 0,
        "all": aggregate(trials), "official_concord_trials": aggregate(native),
        "batches": batches,
        "are_evidence": {"model_calls": are["model_calls"], "validation_checks": are["validation_checks"],
            "local_timings_seconds": are["timings_seconds"],
            "native_event_trajectory_measured": False, "end_to_end_cost_fraction": None,
            "reason": "Existing ARE probe covers original initial states plus constructed mutations, not natural native event trajectories or model runs."},
        "caveats": [
            "Response intervals include server queues, model work, network, and a small amount of transport accounting. They do not identify server compute or decode throughput.",
            "Residual includes real tools, projection, runtime bookkeeping, source-hash audits, serialization and logging. It is deliberately over-inclusive and not a measured tool or Concord cost.",
            "Task timers begin after fixture preparation and end after trace serialization. These are measured loop/recording times, not full experiment lifecycle wall times.",
            "Refresh timer covers refresh calls only; view registration and other source checks are outside it. Zeroing it provides a ceiling for that timed component, not all validation.",
            "Fixed-path latency ceiling assumes the exact same model calls and response timings. An algorithm changing model behavior has no such bound and requires fresh controlled runs.",
            "Identical repeated read-call signatures are opportunities to inspect, not proven redundant work: source state may have changed and identical queries may be required.",
            "Runs contain real model decisions on original questions, with controlled updates. They are not naturally occurring dynamic production workloads.",
            "No cross-arm timing significance, new accuracy result, or new token saving inferred from this historical diagnostic.",
        ],
    }
    for relative, expected in manifest.items():
        if digest(ROOT/relative) != expected:
            raise ValueError("Frozen input changed: " + relative)
    save(output/"trials.json", trials)
    save(output/"summary.json", report)
    print(json.dumps({"all": report["all"], "official_concord_trials": report["official_concord_trials"],
                      "query_refresh_incremental": batches["concord-query-refresh-closed-20261024"]["arms"]["incremental"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.output.resolve())
