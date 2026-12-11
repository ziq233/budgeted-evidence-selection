"""Independent, offline audit of actual native ARE traces and wire ledgers.

Reads completed_events and world_logs only, never the trace's future events,
oracle actions, initial app state, hints, or judge answers. No model/tool calls.
Callback order is not transaction order; a WRITE call is not proof of a value
change. Neither a repeated-return change nor conflicting history proves an
incorrect action. This module deliberately leaves those causal claims unknown.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def strict_json(text: str) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def jsonl(path: Path, *, expected_empty: bool = False) -> list[dict[str, Any]]:
    if expected_empty and not path.exists():
        return []
    return [strict_json(line) for line in path.read_text().splitlines() if line.strip()]


def _usage(body):
    usage = body.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Missing usage")
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage.get(field)) is not int or usage[field] < 0:
            raise ValueError("Invalid " + field)
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError("Token sum mismatch")
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    if type(cached) is not int or not 0 <= cached <= usage["prompt_tokens"]:
        raise ValueError("Invalid cached_tokens")
    return {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")} | {"cached_tokens": cached}


def audit_ledger(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    stated = strict_json((directory / "usage.json").read_text())
    requests = jsonl(directory / "requests.jsonl", expected_empty=stated["attempts"] == 0)
    responses = jsonl(directory / "responses.jsonl", expected_empty=stated["responses"] == 0)
    issues, unknown_usage, redacted = [], [], []
    by_number = {}
    for row in requests:
        number = row["request_number"]
        if number in by_number:
            issues.append(f"duplicate request {number}")
        by_number[number] = row
        if digest(row["payload"]) != row["payload_sha256"]:
            issues.append(f"request payload hash mismatch {number}")
    if sorted(by_number) != list(range(1, len(requests) + 1)):
        issues.append("request numbers are not unique contiguous dispatch sequence")
    seen_responses = set()
    totals = defaultdict(lambda: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                 "total_tokens": 0, "cached_tokens": 0, "api_seconds": 0.0})
    for row in responses:
        number = row["request_number"]
        if number in seen_responses:
            issues.append(f"duplicate response {number}")
        seen_responses.add(number)
        request = by_number.get(number)
        if request is None:
            issues.append(f"response without request {number}")
        elif request["role"] != row["role"]:
            issues.append(f"role mismatch {number}")
        if row["redacted"]:
            redacted.append(number)
        elif hashlib.sha256(row["raw_response"].encode()).hexdigest() != row["raw_response_sha256"]:
            issues.append(f"response byte hash mismatch {number}")
        try:
            usage = _usage(strict_json(row["raw_response"]))
        except (ValueError, TypeError, AttributeError) as error:
            unknown_usage.append({"request_number": number, "reason": str(error)})
            continue
        target = totals[row["role"]]
        target["requests"] += 1
        for key, value in usage.items():
            target[key] += value
        target["api_seconds"] += row["elapsed_seconds"]
    missing = sorted(set(by_number) - seen_responses)
    if stated["attempts"] != len(requests) or stated["responses"] != len(responses):
        issues.append("usage.json attempt/response counts differ from wire journal")
    if stated["accounted_responses"] != sum(item["requests"] for item in totals.values()):
        issues.append("usage.json accounted_responses differs from recoverable usage")
    if set(stated["roles"]) != set(totals):
        issues.append("usage.json role set differs from responses")
    for role, values in totals.items():
        for key, value in values.items():
            declared = stated["roles"].get(role, {}).get(key)
            equal = math.isclose(value, declared, rel_tol=1e-9, abs_tol=1e-8) if key == "api_seconds" and isinstance(declared, (int, float)) else value == declared
            if not equal:
                issues.append(f"usage.json role total differs: {role}.{key}")
    total_tokens = sum(item["total_tokens"] for item in totals.values())
    if total_tokens != stated["total_tokens"]:
        issues.append("usage.json grand total differs from raw responses")
    complete = not issues and not missing and not unknown_usage
    if bool(stated["accounting_complete"]) != complete:
        issues.append("usage.json accounting_complete differs from independent audit")
        complete = False
    return {
        "attempts": len(requests), "responses": len(responses),
        "roles": dict(totals), "workflow_total_tokens": total_tokens,
        "missing_response_request_numbers": missing, "unknown_usage": unknown_usage,
        "redacted_response_original_hash_unverifiable": redacted,
        "integrity_issues": issues, "accounting_complete": complete,
        "latched_failure": stated["failure"],
        "timing_scope": "api_seconds sums overlapping HTTP durations, not task wall time or decode throughput",
        "cost_scope": "Includes agent and original online judge; offline audit makes no service calls",
    }


@lru_cache(maxsize=1)
def declared_operations():
    """Read only explicit method declarations from the pinned original source."""
    apps = Path(__file__).resolve().parents[2] / "reproductions/are-20261026/upstream/are/simulation/apps"
    classes = {}
    for source in sorted(apps.glob("*.py")):
        for node in ast.parse(source.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name in classes:
                raise ValueError(f"Ambiguous native app class: {node.name}")
            methods = {}
            for method in node.body:
                if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                operation = None
                for decorator in method.decorator_list:
                    if not isinstance(decorator, ast.Call):
                        continue
                    name = getattr(decorator.func, "id", getattr(decorator.func, "attr", ""))
                    if name != "event_registered":
                        continue
                    for keyword in decorator.keywords:
                        if keyword.arg == "operation_type" and isinstance(keyword.value, ast.Attribute):
                            operation = keyword.value.attr.lower()
                methods[method.name] = operation
            classes[node.name] = ([base.id for base in node.bases if isinstance(base, ast.Name)], methods)

    def lookup(class_name, method, visited=()):
        if class_name in visited or class_name not in classes:
            return None
        bases, methods = classes[class_name]
        if method in methods:
            return methods[method]
        values = {lookup(base, method, (*visited, class_name)) for base in bases} - {None}
        return next(iter(values)) if len(values) == 1 else None

    return lookup


def audit_completed_calls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    last_reads, repeats = {}, []
    successful_writes = []
    declaration_counts = Counter()
    operation_conflicts, declared_background_writes = [], []
    ids = set()
    for expected, row in enumerate(rows, 1):
        if row["sequence"] != expected or row["event_id"] in ids:
            raise ValueError("Completed-call journal is not a unique contiguous callback sequence")
        ids.add(row["event_id"])
        initiator, operation = row["initiator"].upper(), (row["operation_type"] or "unknown").lower()
        failed = row["exception"] is not None
        counts[f"{initiator}:{operation}:{'exception' if failed else 'returned'}"] += 1
        declared = declared_operations()(row["app_class"], row["function"])
        declaration_counts[f"{initiator}:{declared or 'unknown'}:{'exception' if failed else 'returned'}"] += 1
        if declared is not None and declared != operation:
            operation_conflicts.append({"sequence": row["sequence"], "app_class": row["app_class"],
                                       "function": row["function"], "event_operation_type": operation,
                                       "method_declared_operation_type": declared})
        if declared == "write" and not failed and initiator in {"ENV", "USER"}:
            declared_background_writes.append(row["sequence"])
        if operation == "write" and not failed:
            successful_writes.append(row)
        if initiator != "AGENT" or operation != "read" or failed:
            continue
        key = digest([row["app_class"], row["app_name"], row["function"], row["arguments"]])
        previous = last_reads.get(key)
        if previous is not None:
            intervening = [item for item in successful_writes if previous["sequence"] < item["sequence"] < row["sequence"] and item["app_name"] == row["app_name"]]
            repeats.append({
                "app_name": row["app_name"], "function": row["function"], "query_sha256": key,
                "before_sequence": previous["sequence"], "after_sequence": row["sequence"],
                "raw_return_changed": digest(previous["return_value"]) != digest(row["return_value"]),
                "before_return_sha256": digest(previous["return_value"]),
                "after_return_sha256": digest(row["return_value"]),
                "intervening_same_app_write_callback_sequences": [item["sequence"] for item in intervening],
                "intervening_background_write_callback_sequences": [item["sequence"] for item in intervening if item["initiator"].upper() in {"ENV", "USER"}],
                "causal_source_change_confirmed": None,
            })
        last_reads[key] = row
    return {
        "completed_calls": len(rows), "counts": dict(sorted(counts.items())),
        "background_successful_write_calls": sum(item["initiator"].upper() in {"ENV", "USER"} for item in successful_writes),
        "method_declaration_counts": dict(sorted(declaration_counts.items())),
        "event_vs_method_operation_conflicts": operation_conflicts,
        "background_successful_declared_write_sequences": declared_background_writes,
        "repeated_identical_agent_read_pairs": repeats,
        "changed_raw_return_pairs": sum(item["raw_return_changed"] for item in repeats),
        "source_contract_coverage": "unknown: journal does not bind results to atomic source versions",
        "notes": ["Completion callback order is not serializable execution order.",
                  "Raw return was captured before AppTool llm_formatter, not necessarily final model-visible text.",
                  "Successful WRITE calls can be idempotent; they are not proof that state changed.",
                  "Imported event operation labels can disagree with method decorators; both are retained, not silently substituted.",
                  "READ includes controls such as wait_for_notification; READ is not a purity certificate."],
    }


def audit_event_identity(completed, calls, native_log: str):
    def primitive_args(arguments):
        parsed = {}
        for argument in arguments or []:
            value, kind = argument["value"], argument["value_type"]
            if value is None:
                parsed[argument["name"]] = None
            elif kind == "str":
                parsed[argument["name"]] = value
            elif kind in {"dict", "list", "int", "float"}:
                parsed[argument["name"]] = strict_json(value)
            elif kind == "bool" and value in {"True", "False"}:
                parsed[argument["name"]] = value == "True"
            else:
                return None
        return parsed

    comparable = [row for row in completed if row["event_type"] in {"AGENT", "ENV", "USER"} and row.get("action")]
    by_export_id = {row["event_id"]: row for row in comparable}
    sidecar_ids = {row["event_id"] for row in calls}
    aliases = {}
    for old, new in re.findall(r"are\.simulation\.scenarios\.utils\.turn_conditions: Replacing event id (\S+) with id (\S+) for future placeholder resolution\.", native_log):
        if old == new:
            continue
        if old in aliases and aliases[old] != new:
            raise ValueError("Conflicting native event-ID rename records")
        aliases[old] = new
    resolved_ids, verified_aliases, mismatches = set(), [], []
    for row in calls:
        original, target = row["event_id"], row["event_id"]
        seen = set()
        while target in aliases:
            if target in seen:
                raise ValueError("Cycle in native event-ID rename records")
            seen.add(target)
            target = aliases[target]
        resolved_ids.add(target)
        exported = by_export_id.get(target)
        if exported is None:
            continue
        action = exported["action"]
        args = primitive_args(action.get("args"))
        arguments_equal = args == row["arguments"] if args is not None else None
        fields_equal = (
            exported["event_type"] == row["initiator"]
            and exported["event_time"] == row["event_time_native"]
            and action["app"] == row["app_name"]
            and action["function"] == row["function"]
        )
        if not fields_equal or arguments_equal is False:
            mismatches.append({"sidecar_sequence": row["sequence"], "exported_event_id": target})
        if original != target:
            verified_aliases.append({"original_event_id": original, "exported_event_id": target,
                                     "sequence": row["sequence"], "identity_fields_equal": fields_equal,
                                     "primitive_arguments_equal": arguments_equal,
                                     "evidence": "native turn_conditions runtime rename log; no oracle content read"})
    return {
        "exported_completed_event_count": len(completed), "exported_public_call_count": len(comparable),
        "raw_export_ids_missing_from_sidecar": sorted(set(by_export_id) - sidecar_ids),
        "raw_sidecar_ids_missing_from_export": sorted(sidecar_ids - set(by_export_id)),
        "public_export_ids_missing_from_sidecar": sorted(set(by_export_id) - resolved_ids),
        "sidecar_ids_missing_from_export": sorted(resolved_ids - set(by_export_id)),
        "duplicate_export_public_ids": len(comparable) - len(by_export_id),
        "duplicate_resolved_sidecar_ids": len(calls) - len(resolved_ids),
        "native_renames_verified": verified_aliases, "identity_field_mismatches": mismatches,
        "note": "Upstream turn_conditions mutates matched event IDs after successful turns. Only explicit runtime rename records are accepted, with independent time/app/function/initiator equality; all raw differences remain visible.",
    }


def _native_wire_messages(messages):
    result = []
    for message in messages:
        role = {"tool-response": "user", "tool-call": "assistant"}.get(message["role"], message["role"])
        content = message.get("content", "")
        if message.get("attachments"):
            parts = [{"type": "text", "text": content}] if content else []
            for attachment in message["attachments"]:
                if (not isinstance(attachment, dict)
                        or not isinstance(attachment.get("mime"), str)
                        or not attachment["mime"].startswith("image/")
                        or not isinstance(attachment.get("base64_data"), str)):
                    return None
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{attachment['mime']};base64,{attachment['base64_data']}"
                }})
            content = parts
        result.append({"role": role, "content": content})
    return result


def audit_world_logs(world_logs, requests):
    logs = [strict_json(item) if isinstance(item, str) else item for item in world_logs]
    input_hashes, multimodal_inputs, native_input_count = set(), 0, 0
    pending_call = None
    observations, repeats, previous_by_query = [], [], {}
    step = 0
    for log_index, log in enumerate(logs):
        kind = log["log_type"]
        if kind == "llm_input":
            native_input_count += 1
            if any(message.get("attachments") for message in log["content"]):
                multimodal_inputs += 1
            converted = _native_wire_messages(log["content"])
            if converted is not None:
                input_hashes.add(digest(converted))
        if kind == "tool_call":
            pending_call = log
        if kind in {"observation", "error"}:
            step += 1
        if kind == "error":
            pending_call = None
        if kind != "observation":
            continue
        content = log["content"]
        body = re.sub(r"<\|attachment:(\d+)\|>", "", content)
        frame = f"[OUTPUT OF STEP {step}] Observation:\n***\n{body}\n***\n"
        row = {"log_index": log_index, "log_id": log["id"], "step": step,
               "body_sha256": digest(body), "native_frame_sha256": digest(frame),
               "attachments_present": bool(log.get("attachments")),
               "tool_name": pending_call["tool_name"] if pending_call else None,
               "model_request_numbers": []}
        if pending_call is not None:
            query = digest([pending_call["tool_name"], pending_call["tool_arguments"]])
            row["query_sha256"] = query
            previous = previous_by_query.get(query)
            if previous is not None:
                repeats.append({"tool_name": row["tool_name"], "query_sha256": query,
                                "before_log_index": previous["log_index"], "after_log_index": log_index,
                                "observation_text_changed": previous["body_sha256"] != row["body_sha256"],
                                "attachments_present": row["attachments_present"] or previous["attachments_present"],
                                "coexposed_agent_request_numbers": []})
            previous_by_query[query] = row
        observations.append(row)
        pending_call = None
    by_frame = defaultdict(list)
    for row in observations:
        by_frame[row["native_frame_sha256"]].append(row)
    agent_requests, unmatched_inputs, multimodal_requests, ambiguous_bindings = [], [], [], []
    unavailable_native_inputs = []
    for request in requests:
        if request["role"] != "agent":
            continue
        number = request["request_number"]
        agent_requests.append(number)
        messages = request["payload"]["messages"]
        if digest(messages) not in input_hashes:
            if native_input_count == 0:
                unavailable_native_inputs.append(number)
            elif any(not isinstance(message.get("content"), str) for message in messages):
                multimodal_requests.append(number)
            else:
                unmatched_inputs.append(number)
        for message in messages:
            content = message.get("content")
            if not isinstance(content, str):
                continue
            matches = by_frame.get(digest(content), [])
            if len(matches) > 1:
                ambiguous_bindings.append({"request_number": number, "log_indices": [row["log_index"] for row in matches]})
            elif len(matches) == 1:
                matches[0]["model_request_numbers"].append(number)
    by_index = {row["log_index"]: row for row in observations}
    for pair in repeats:
        before = by_index[pair["before_log_index"]]
        after = by_index[pair["after_log_index"]]
        pair["coexposed_agent_request_numbers"] = sorted(set(before["model_request_numbers"]) & set(after["model_request_numbers"]))
    return {
        "native_log_counts": dict(Counter(row["log_type"] for row in logs)),
        "native_observations": observations, "repeated_identical_tool_call_observations": repeats,
        "agent_request_count": len(agent_requests),
        "agent_request_input_not_matched_to_native_logs": unmatched_inputs,
        "agent_requests_unverified_missing_native_logs": unavailable_native_inputs,
        "native_input_log_count": native_input_count,
        "multimodal_request_input_provenance_unverified": multimodal_requests,
        "multimodal_native_input_count": multimodal_inputs,
        "ambiguous_observation_frame_bindings": ambiguous_bindings,
        "input_provenance_scope": "Exact whole message arrays, including supported image attachments, match native LLMInputLog; this is not an independent audit of the native prompt builder.",
        "stale_exposure_confirmed": None, "incorrect_action_from_stale_observation_confirmed": None,
        "notes": ["Different historical results for the same query can legitimately coexist; this is not proof of current-state misuse.",
                  "Observation frame bindings use the pinned native default formatter and reject ambiguity; no substring matching."]}


def audit_trial(directory: str | Path, *, trace_path: str | Path | None = None) -> dict[str, Any]:
    directory = Path(directory)
    result = strict_json((directory / "result.json").read_text())
    if result.get("is_concord_result") is not False:
        raise ValueError("This opportunity audit requires an explicitly native-only result")
    if trace_path is None:
        trace_path = result.get("native_result", {}).get("export_path")
    if not trace_path:
        raise ValueError("No native exported trace; cannot report completed-trace audit")
    path = Path(trace_path)
    trace_bytes = path.read_bytes()
    trace = strict_json(trace_bytes.decode())
    if hashlib.sha256(trace_bytes).hexdigest() != result["trace_sha256"]:
        raise ValueError("Exported trace differs from result.json hash")
    calls = jsonl(directory / "completed_calls.jsonl")
    ledger = audit_ledger(directory)
    requests = jsonl(directory / "requests.jsonl", expected_empty=ledger["attempts"] == 0)
    completed = trace["completed_events"]
    identities = audit_event_identity(completed, calls, (directory / "native.log").read_text())
    agent_logs_path = result.get("agent_logs_path")
    if agent_logs_path is not None:
        log_path = Path(agent_logs_path)
        log_bytes = log_path.read_bytes()
        if hashlib.sha256(log_bytes).hexdigest() != result["agent_logs_sha256"]:
            raise ValueError("Native agent-log sidecar differs from result.json hash")
        agent_rows = jsonl(log_path)
        for sequence, row in enumerate(agent_rows, 1):
            if row["sequence"] != sequence or row["source"] != "native_BaseAgent_log_callback":
                raise ValueError("Native agent-log sidecar has invalid sequence/source")
        world_logs = [row["log"] for row in agent_rows]
        world_log_source = "explicit hashed native_BaseAgent_log_callback sidecar"
    else:
        world_logs = trace["world_logs"]
        world_log_source = "native HF world_logs (may be unavailable/empty; never reconstructed from requests)"
    world = audit_world_logs(world_logs, requests)
    world["log_source"] = world_log_source
    report = {
        "task_id": result["task_id"], "run_status": result["status"],
        "native_result": result.get("native_result"), "is_concord_result": False,
        "ledger": ledger, "calls": audit_completed_calls(calls), "world_logs": world,
        "audit_schema_version": 2,
        "export_vs_sidecar": identities,
        "claims": {
            "official_concord_score_available": False,
            "safe_complete_source_contract_available": False,
            "token_saving_or_accuracy_improvement_established": False,
            "causal_staleness_failure_established": False,
            "future_or_oracle_fields_used_by_this_audit": False,
            "audit_model_calls": 0,
        },
    }
    report["artifact_integrity_verified"] = (
        ledger["accounting_complete"]
        and not identities["public_export_ids_missing_from_sidecar"]
        and not identities["sidecar_ids_missing_from_export"]
        and not identities["duplicate_export_public_ids"]
        and not identities["duplicate_resolved_sidecar_ids"]
        and not identities["identity_field_mismatches"]
    )
    report["agent_input_provenance_verified"] = (
        not world["agent_request_input_not_matched_to_native_logs"]
        and not world["multimodal_request_input_provenance_unverified"]
        and not world["agent_requests_unverified_missing_native_logs"]
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = audit_trial(arguments.trial, trace_path=arguments.trace)
    with arguments.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(arguments.output), "is_concord_result": False,
                      "accounting_complete": report["ledger"]["accounting_complete"],
                      "artifact_integrity_verified": report["artifact_integrity_verified"],
                      "agent_input_provenance_verified": report["agent_input_provenance_verified"],
                      "completed_calls": report["calls"]["completed_calls"],
                      "raw_return_changed_pairs": report["calls"]["changed_raw_return_pairs"]}))
    if not report["artifact_integrity_verified"] or not report["agent_input_provenance_verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
