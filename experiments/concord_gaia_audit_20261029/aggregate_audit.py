"""Offline aggregation of the frozen twelve native tasks, with explicit limits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from experiments.concord_gaia_audit_20261029.trace_audit import audit_ledger, declared_operations, jsonl


# Post-run interpretation, never an agent instruction or an intervention policy.
CASE_NOTES = {
    0: ("successful_native_run", "Two real incoming emails were handled; no stale-fact error established.",
        ["completed_calls 11/12: actual incoming emails", "native result success=True"]),
    1: ("premature_polling_before_completion_report", "After placing the order and emailing the friend, the agent waits/searches before the requested initial completion report. The scenario never advances from its initial turn.",
        ["calls 5/6: checkout and email completed", "calls 7-19: wait/search repetition", "native rationale: turn -1 but nb_turns=2"]),
    2: ("successful_native_run", "Actual cancellation, reply, and inventory update were handled. Repeated list_cart output changes occur amid the agent's own cart mutations; no causal stale-fact failure established.",
        ["ENV calls 14/15/16", "list_cart calls 6/22", "native result success=True"]),
    3: ("notification_and_tool_observability_confound", "MEDIUM omits the actual cab-status update notification. The separately audited official HIGH preset wakes the agent, but a fresh tool read returns DELAYED with zero numeric delay; the completed update's 15-minute driver message was not delivered to the agent. This is not established stale-context misuse.",
        ["main ENV call 8; no subsequent model call before original time limit", "native rationale: turn 0 but nb_turns=3; recorded duration 1811.887 seconds", "HIGH calls 8/9/10 and comparison-audit.json", "cab_observability_repro: current-status READ mutates delay/history"]),
    4: ("premature_polling_before_completion_report", "The agent omits the requested first-checkout total-price report and polls unchanged order details until the original 80-step limit. The final user messages are native iteration-limit errors, not task completion reports.",
        ["27 get_order_details and 26 wait_for_notification calls", "calls 82/83: Max iterations (80) reached", "no ENV calls; native rationale turn -1"]),
    5: ("premature_polling_before_completion_report", "Three checkouts complete, followed by repeated fresh processed-status reads and waits without any send_message_to_user completion report; no environmental update occurs.",
        ["checkout calls 10/12/14", "49 get_order_details calls, 16 waits", "no send_message_to_user; native rationale turn -1"]),
    6: ("action_argument_or_scorer_scope", "The group-recipient argument contains three people while the reference expects two. The API adds the current user and deduplicates; state-equivalence scoring sensitivity is possible but is not proven. There is no ENV update or online judge call.",
        ["call 2: calendar attendees; calls 3-5: identities; call 6: group creation", "native structural argument rejection; online_judge requests=0"]),
    7: ("successful_native_run", "Actual new email requirements were handled successfully; no causal stale-fact failure established.",
        ["ENV calls 6/7", "native result success=True"]),
    8: ("incomplete_cleanup_after_change", "The new preference was read and included in an actual model request. The agent changes the selection and appointment, but omits removing the previously saved apartment and one required calendar deletion. That old apartment was already saved before this task; this is incomplete goal/state cleanup, not failure to roll back an earlier save by this run, and not established old-fact misuse.",
        ["initial search call 2: old apartment already saved=true", "ENV call 14; call 15 reads update; agent request 20 contains it", "calls 16/17/18: new save/delete/new appointment", "no remove_saved_apartment; native result retains failure"]),
    9: ("action_argument_or_scorer_scope", "The original listing distinguishes six unsaved and three already saved properties. After saving six and reading all nine as saved, the email lists nine. The judge accepts the six properties' content but rejects inclusion of the old three: new-this-task versus all-saved scope, not established stale evidence.",
        ["call 2 initial listing; calls 21-26 save six; call 41 rereads nine saved", "call 42 email; call 43 user report", "judge response 45; no ENV calls"]),
    10: ("successful_native_run", "Actual incoming replies were handled. list_cart changes after the agent's own cart writes and remains historical alongside the new observation; this does not establish incorrect use.",
         ["ENV calls 15/16", "list_cart calls 18/22 with writes 19/20/21", "native result success=True"]),
    11: ("judge_reference_text_coverage", "New invitations were read, conflicts deleted and a cab booked. The recorded online judge rejects the apology email for lacking appreciation of recipients' understanding, although the original request asks for an apology and inability-to-attend explanation. Preserve the official failure; no causal stale-fact error established.",
         ["ENV calls 6/7; reads 10/11; deletions 12/13; booking 16; email 19", "judge response 23"]),
}


def load(path):
    return json.loads(Path(path).read_text())


def add_cost(target, role_costs):
    for role, values in role_costs.items():
        for key, value in values.items():
            target[role][key] += value


def write_owned(path, value):
    if path.exists():
        existing = load(path)
        if existing.get("generated_by") != "aggregate_audit.py":
            raise ValueError(f"Refusing to overwrite another artifact: {path}")
        if existing.get("phase") == "preliminary" and value["phase"] == "final":
            snapshot = path.with_name(path.stem + ".preliminary.json")
            if snapshot.exists():
                raise FileExistsError(snapshot)
            snapshot.write_bytes(path.read_bytes())
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def aggregate(output: Path):
    protocol = load(output / "protocol.json")
    if len(protocol["tasks"]) != 12 or protocol["is_official_concord_baseline"] is not False:
        raise ValueError("Expected original native-only twelve-task protocol")
    cases, completed_audits, pending = [], [], []
    cost_groups = {name: defaultdict(lambda: defaultdict(int)) for name in ("successful", "failed", "pending")}
    environment_calls, operation_conflicts = [], []
    all_observed_tokens = 0
    for index, spec in enumerate(protocol["tasks"]):
        trial = output / f"{index:02d}-{spec['id']}"
        kind, explanation, evidence = CASE_NOTES[index]
        row = {"index": index, "task_id": spec["id"], "classification": kind,
               "explanation": explanation, "evidence": evidence,
               "causal_stale_fact_to_wrong_action": "not established",
               "absence_of_staleness_proven": False, "is_concord_result": False}
        if not (trial / "result.json").exists():
            pending.append(index)
            row.update(status="running_or_not_started", native_success=None)
            group = "pending"
            usage = audit_ledger(trial) if (trial / "usage.json").exists() else None
        else:
            result = load(trial / "result.json")
            audit_path = trial / "independent-audit-v2.json"
            if not audit_path.exists():
                audit_path = trial / "independent-audit.json"
            audit = load(audit_path)
            if audit.get("audit_schema_version") != 2:
                raise ValueError("Expected event-rename-aware audit schema 2")
            if not audit["artifact_integrity_verified"] or not audit["agent_input_provenance_verified"]:
                raise ValueError(f"Independent audit not verified for {index}")
            if result.get("is_concord_result") is not False:
                raise ValueError("Native run mislabeled as Concord")
            completed_audits.append(audit)
            usage = audit["ledger"]
            row.update(status=result["status"], native_success=result["native_result"]["success"],
                       native_rationale=result["native_result"]["rationale"],
                       independent_audit_path=str(audit_path),
                       artifact_integrity_verified=True, agent_input_provenance_verified=True)
            group = "successful" if row["native_success"] is True else "failed"
        if usage:
            row["workflow_tokens"] = usage["workflow_total_tokens"]
            row["role_costs"] = usage["roles"]
            row["cost_accounting_complete_as_observed"] = usage["accounting_complete"]
            add_cost(cost_groups[group], usage["roles"])
            all_observed_tokens += usage["workflow_total_tokens"]
        calls_path = trial / "completed_calls.jsonl"
        calls = jsonl(calls_path) if calls_path.exists() else []
        row["actual_environment_calls"] = []
        for call in calls:
            declared = declared_operations()(call["app_class"], call["function"])
            if declared is not None and declared != call["operation_type"]:
                operation_conflicts.append({"index": index, "sequence": call["sequence"],
                                            "event_label": call["operation_type"], "method_declaration": declared})
            if call["initiator"] == "ENV":
                event = {"index": index, "sequence": call["sequence"], "app": call["app_name"],
                         "function": call["function"], "event_operation_type": call["operation_type"],
                         "method_declared_operation_type": declared, "exception": call["exception"]}
                row["actual_environment_calls"].append(event)
                environment_calls.append(event)
        row["actual_api_function_counts"] = dict(Counter(call["function"] for call in calls))
        cases.append(row)
    phase = "preliminary" if pending else "final"
    metadata = {"generated_by": "aggregate_audit.py", "phase": phase, "created_time_ns": time.time_ns(),
                "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "frozen_tasks": 12, "completed_tasks": len(completed_audits), "pending_indices": pending,
                "is_concord_result": False}
    case_report = {**metadata, "cases": cases}
    success_tokens = sum(values["total_tokens"] for values in cost_groups["successful"].values())
    failed_tokens = sum(values["total_tokens"] for values in cost_groups["failed"].values())
    pending_tokens = sum(values["total_tokens"] for values in cost_groups["pending"].values())
    loops = [row for row in cases if row["classification"] == "premature_polling_before_completion_report"]
    loop_tokens = sum(row.get("workflow_tokens", 0) for row in loops)
    main_cost = {"completed_success_tokens": int(success_tokens), "completed_failure_tokens": int(failed_tokens),
                 "pending_observed_tokens": int(pending_tokens), "all_main_observed_tokens": all_observed_tokens,
                 "failure_loop_case_indices": [row["index"] for row in loops], "failure_loop_tokens": loop_tokens,
                 "failure_token_share_of_completed": failed_tokens / (success_tokens + failed_tokens),
                 "failure_loop_token_share_of_completed": loop_tokens / (success_tokens + failed_tokens),
                 "role_costs_by_result": {name: {role: dict(values) for role, values in groups.items()} for name, groups in cost_groups.items()}}
    project_runs = output.parent
    preflight = next((project_runs / "concord-gaia-native-20261029-v1").glob("00-*"))
    high = next((project_runs / "concord-gaia-notify-probe-20261029-v1").glob("03-*"))
    extra = {"preflight_integration_failure": audit_ledger(preflight), "exploratory_existing_high_preset": audit_ledger(high)}
    completed_rows = [row for row in cases if row["native_success"] is not None]
    repeats = [
        {"index": row["index"], **pair}
        for row, audit in zip(completed_rows, completed_audits, strict=True)
        for pair in audit["calls"]["repeated_identical_agent_read_pairs"]
    ]
    changed = [pair for pair in repeats if pair["raw_return_changed"]]
    stats = {
        "native_successes_completed": sum(row["native_success"] is True for row in cases),
        "native_failures_completed": sum(row["native_success"] is False for row in cases),
        "completed_tasks_artifact_integrity_verified": sum(a["artifact_integrity_verified"] for a in completed_audits),
        "completed_tasks_input_provenance_verified": sum(a["agent_input_provenance_verified"] for a in completed_audits),
        "verified_native_agent_requests": sum(a["world_logs"]["agent_request_count"] for a in completed_audits),
        "completed_public_call_records": sum(a["calls"]["completed_calls"] for a in completed_audits),
        "actual_environment_calls_including_pending_prefix": environment_calls,
        "tasks_with_actual_environment_calls": sorted({row["index"] for row in environment_calls}),
        "successful_environment_calls_declared_write": sum(row["method_declared_operation_type"] == "write" and row["exception"] is None for row in environment_calls),
        "event_vs_declared_operation_conflicts": operation_conflicts,
        "same_query_read_repeat_pairs": len(repeats),
        "same_query_read_repeat_pairs_excluding_wait": sum(pair["function"] != "wait_for_notification" for pair in repeats),
        "changed_same_query_raw_return_pairs": changed,
        "confirmed_stale_fact_to_wrong_action_chains": 0,
        "confirmed_chain_count_is_not_a_proof_of_absence": True,
    }
    aggregate_report = {**metadata, "main_cost": main_cost, "statistics": stats,
                        "separate_costs": extra,
                        "grand_total_observed_tokens": all_observed_tokens + sum(value["workflow_total_tokens"] for value in extra.values()),
                        "limits": [
                            "This is native ARE/GAIA2 problem discovery with a Qwen wire adapter; no official Concord loop or safe complete atomic source contract was evaluated.",
                            "Completed ENV calls are actual natural event executions. Successful declared WRITE is not a global proof of value change, and imported event labels can be wrong.",
                            "Same-query comparisons miss un-reread facts, write-tool state observations and derived reasoning; no established stale failure is not proof of absence.",
                            "Official successes/failures remain unchanged. Alternative post-run explanations do not rescore tasks.",
                            "Failures dominate cost; shortening failed loops must not be presented as successful-task efficiency.",
                            "The dispatch amendment introduces concurrency, affecting service latency, prefix-cache behavior and measured native time. No speed or confirmatory accuracy effect is inferred.",
                            "The HIGH probe is a post-observation existing-preset diagnostic, not a new method or an independent holdout.",
                            "No task was replaced based on result. All twelve remain in the manifest and denominator; running trials are explicitly pending.",
                        ]}
    write_owned(output / "case-analysis.json", case_report)
    write_owned(output / "aggregate-audit.json", aggregate_report)
    return aggregate_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = aggregate(args.output.resolve())
    print(json.dumps({key: report[key] for key in ("phase", "completed_tasks", "pending_indices", "grand_total_observed_tokens")}))


if __name__ == "__main__":
    main()
