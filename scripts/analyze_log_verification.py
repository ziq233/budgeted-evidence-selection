"""Offline, task-specific verification audit of the 2026-09-22 log trials.

Reads historical evidence only. Writes one new JSON with exclusive creation;
never runs recorded commands, imports the Agent runtime, or calls a model.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex


ROOT = Path(__file__).resolve().parent.parent
BEFORE = "through_first_successful_query"
AFTER = "after_first_successful_query"
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_prompt_tokens")
# Manually reviewed complete -c bodies, not keyword matches for arbitrary code.
# Each body only reads source logs / selects existing rows and prints checks.
REVIEWED_PYTHON_CHECKS = {
    "831f484fcb4f276d28ca59826f7179d2ee658c500f09a146267ce20b9f41d941": "source_log_aggregation",
    "300e97b15db56c58e08efe87c2c8d223d0fbe3b2e81665051fd9aa47420426ab": "database_rows",
    "a88288016a22ce1f1a68fa9c43865ad1f24378dd137b9ff2a1af77cd2e25d111": "source_log_aggregation",
    "35e11fb72854861e7aa1bd1f4f70aac2ac075e3d12bdbf6d192937db1f24b40a": "source_log_aggregation",
    "04dc0fd33393227033e7e81d9c5079bbd40e5045f8a6bbb3a40ccec2370f76ee": "source_log_aggregation",
    "59836786a122b42c1bf4477fbde5df3d890204c120abfa014c7a78315e9ec289": "database_rows",
    "36e6fd58c78f1ff58630e71bb725388066940303f2ec267daf0d8894b8f974db": "database_aggregation",
    "eec2eea96e0477afaee1d6ffe7578514bd5b68b6c9ab221a55424d88f1e02d4b": "source_log_aggregation",
    "ab5693d422a5f7217ec5eb838cfcc814f8cbebc77af808522f1ccffcb0603a30": "database_aggregation",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [(line, json.loads(text)) for line, text in
            enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if text.strip()]


def usage(response):
    u = response["usage"]
    result = {key: u[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    result["cached_prompt_tokens"] = u["prompt_tokens_details"]["cached_tokens"]
    require(all(type(value) is int and value >= 0 for value in result.values()),
            "Token usage fields must be explicit nonnegative integers")
    require(result["prompt_tokens"] + result["completion_tokens"] == result["total_tokens"],
            "Prompt/completion usage mismatch")
    require(result["cached_prompt_tokens"] <= result["prompt_tokens"],
            "Cached input exceeds total input tokens")
    return result


def classification(category, subtype, reason, uncertain=False):
    return {"category": category, "subtype": subtype,
            "intent_uncertain": uncertain, "interpretation": reason}


def classify(function, result, completed_query):
    """Descriptive actions, not a verdict that an action is necessary/wasted."""
    args = json.loads(function["arguments"])
    name = function["name"]
    if name == "read_file" and args.get("path") == "incident_summary.json":
        return classification("business_result_verification", "read_output",
                              "Read the requested artifact; task explicitly asks to verify it.")
    if name != "run_command":
        return classification("unknown_or_mixed", "unreviewed_tool",
                              "No reviewed task-specific interpretation; manual review required.", True)
    argv = args.get("argv", [])
    if not argv:
        return classification("unknown_or_mixed", "empty_command", "No command to interpret.", True)
    python = Path(argv[0]).name in ("python", "python3")
    if python and len(argv) >= 2 and argv[1] == "query_errors.py":
        if "--help" in argv or "-h" in argv:
            return classification("auxiliary_exploration", "script_help",
                                  "Inspect interface; help does not execute the business query.")
        if result["ok"]:
            require(json.loads(result["stdout"]).get("output") == "incident_summary.json",
                    "Query did not confirm the expected artifact")
            return classification("repeated_query" if completed_query else "first_successful_query",
                                  "query_script", "Run the required query script and write its artifact.")
        return classification("query_attempt_failed", "query_script", "Business query failed.")
    if python and argv[1:] == ["-m", "json.tool", "incident_summary.json"]:
        return classification("business_result_verification", "json_syntax",
                              "Parse/format output JSON; does not independently check arithmetic.")
    if python and len(argv) == 3 and argv[1] == "-c":
        body_hash = hashlib.sha256(argv[2].encode()).hexdigest()
        if body_hash in REVIEWED_PYTHON_CHECKS:
            return classification("business_result_verification", REVIEWED_PYTHON_CHECKS[body_hash],
                                  "Reviewed code cross-checks error records/counts/means; no artifact replacement.")
        return classification("unknown_or_mixed", "unreviewed_python",
                              "Arbitrary Python may mix actions; whole body needs manual review.", True)
    # The one recorded shell wrapper has exactly one shasum command. Reject
    # operators rather than pretending a compound shell command has one purpose.
    unwrapped = argv
    if len(argv) == 3 and argv[:2] == ["sh", "-c"]:
        if any(char in argv[2] for char in ";|&<>`$\n"):
            return classification("unknown_or_mixed", "compound_shell",
                                  "Shell expression may combine actions; manual review required.", True)
        unwrapped = shlex.split(argv[2])
    if unwrapped[:3] == ["shasum", "-a", "256"] and len(unwrapped) >= 4:
        return classification("environment_fact_recheck", "file_integrity",
                              "Recheck file identity/integrity, relevant to the preserve-inputs constraint.")
    if argv[0] in ("ls", "find"):
        return classification("auxiliary_exploration", "directory_or_path_listing",
                              "Observe paths/metadata; may locate the index or inspect final files. Purpose is not explicit.", True)
    return classification("unknown_or_mixed", "unreviewed_command",
                          "No reviewed interpretation; do not silently assign one purpose.", True)


def audit_trial(folder, record, phase_reference):
    trial_dir = folder / record["name"]
    event_path, api_path = trial_dir / "events.jsonl", trial_dir / "resume_api.jsonl"
    events, api = read_lines(event_path), read_lines(api_path)
    starts = [i for i, (_, event) in enumerate(events) if event["kind"] == "segment_started"]
    require(len(starts) == 2, f"{record['name']}: expected seed plus one resume segment")
    segment = events[starts[-1]:]
    api_by_id = {entry["response"]["id"]: (line, entry) for line, entry in api}
    require(len(api_by_id) == len(api), "Duplicate API response IDs")
    calls, actions, owners = [], [], {}
    completed_query, first_tokens, first_time = False, None, None
    total = 0
    previous_tool = None
    for line, event in segment:
        if event["kind"] == "model_response":
            response = event["response"]
            api_line, entry = api_by_id[response["id"]]
            require(entry["response"] == response, "Raw API response differs from model event")
            require(event["usage"] == response["usage"], "Event usage differs from API usage")
            require(entry["request"]["model"] == response["model"] == "qwen3.8-flash",
                    "Unexpected model; this analysis is scoped to the frozen Flash sample")
            tokens = usage(response)
            total += tokens["total_tokens"]
            message = response["choices"][0]["message"]
            selected = message.get("tool_calls", [])
            require(len(selected) <= 1, "Unexpected multiple tools in a model response")
            require(datetime.fromisoformat(entry["at"]) <= datetime.fromisoformat(event["timestamp"]),
                    "API request timestamp occurs after its response")
            request_tools = [m for m in entry["request"]["messages"] if m["role"] == "tool"]
            preceding_request_tool = request_tools[-1]["tool_call_id"] if request_tools else None
            if previous_tool is not None:
                require(preceding_request_tool == previous_tool, "Prior resumed tool result missing from request history")
            call = {"number": len(calls) + 1, "response_id": response["id"],
                    "phase": AFTER if completed_query else BEFORE,
                    "request_timestamp": entry["at"], "response_timestamp": event["timestamp"],
                    "api_duration_seconds": entry["seconds"],
                    "api_source_line": api_line, "event_source_line": line,
                    "usage": tokens, "cumulative_total_tokens": total,
                    "preceding_resumed_tool_result_id": previous_tool,
                    "last_tool_result_in_request_history": preceding_request_tool,
                    "selected_tool_call_ids": [x["id"] for x in selected],
                    "selected_action_categories": [],
                    "final_answer": not selected}
            calls.append(call)
            for tool in selected:
                require(tool["id"] not in owners, "Duplicate tool call ID")
                owners[tool["id"]] = call
        elif event["kind"] == "tool_result":
            tool = event["call"]
            owner = owners[tool["id"]]
            require(datetime.fromisoformat(owner["response_timestamp"]) <= datetime.fromisoformat(event["timestamp"]),
                    "Tool result timestamp occurs before its selecting response")
            info = classify(tool["function"], event["result"], completed_query)
            action = {"number": len(actions) + 1, "call_id": tool["id"],
                      "phase": AFTER if completed_query else BEFORE,
                      "event_source_line": line, "timestamp": event["timestamp"],
                      "segment_elapsed_seconds": event["segment_elapsed_seconds"],
                      "selected_by_api_call": owner["number"],
                      "function": tool["function"]["name"],
                      "arguments": json.loads(tool["function"]["arguments"]),
                      "ok": event["result"]["ok"], **info}
            actions.append(action)
            owner["selected_action_categories"].append(info["category"])
            previous_tool = tool["id"]
            if info["category"] == "first_successful_query":
                completed_query, first_tokens = True, total
                first_time = event["segment_elapsed_seconds"]
    require(len(calls) == len(api), "Not every API response was matched to a resume event")
    require(len(actions) == len(owners), "Some selected tools have no result")
    require(completed_query, "No first successful query")
    phases = {}
    for phase in (BEFORE, AFTER):
        phase_calls = [c for c in calls if c["phase"] == phase]
        phases[phase] = {"model_calls": len(phase_calls),
                         **{key: sum(c["usage"][key] for c in phase_calls)
                            for key in USAGE_KEYS},
                         "actions": dict(Counter(a["category"] for a in actions if a["phase"] == phase))}
    before_checks = sum(a["phase"] == BEFORE and a["category"] != "first_successful_query" for a in actions)
    after_checks = sum(a["phase"] == AFTER and a["category"] != "repeated_query" for a in actions)
    checks = {
        "events_hash_matches_phase_audit": digest(event_path) == phase_reference["events_sha256"],
        "total_matches_results": total == record["usage"]["total_tokens"],
        "total_matches_phase_audit": total == phase_reference["total_tokens"],
        "first_query_tokens_match": first_tokens == phase_reference["tokens_to_first_query"],
        "later_tokens_match": total - first_tokens == phase_reference["later_tokens"],
        "first_query_time_matches": first_time == phase_reference["first_query_seconds"],
        "pre_checks_match": before_checks == len(phase_reference["pre_query_checks"]),
        "post_checks_match": after_checks == len(phase_reference["post_query_checks"]),
        "repeat_queries_match": sum(a["category"] == "repeated_query" for a in actions) == phase_reference["repeat_queries"],
        "tool_errors_match": sum(not a["ok"] for a in actions) == phase_reference["tool_errors"],
        "prompt_completion_cache_totals_match": all(
            sum(c["usage"][key] for c in calls) == record["usage"][key] for key in USAGE_KEYS),
    }
    require(all(checks.values()), f"{record['name']}: evidence mismatch: {checks}")
    return {"name": record["name"], "scenario": record["scenario"], "mode": record["mode"],
            "phases": phases, "total_tokens": total, "tokens_to_first_query": first_tokens,
            "later_tokens": total - first_tokens, "first_query_seconds": first_time,
            "total_seconds": record["segment"]["elapsed_seconds"],
            "recorded_validation": record["validation"], "consistency_checks": checks,
            "events_sha256": digest(event_path), "api_sha256": digest(api_path),
            "api_calls": calls, "actions": actions}


def analyze(folder):
    records = read_json(folder / "results.json")
    reference = read_json(folder / "phase_audit.json")
    manifest = read_json(folder / "manifest.json")
    require(len(records) == len(reference["trials"]) == 12, "Expected 12 historical trials")
    require(digest(folder / "results.json") == reference["results_sha256"], "Results hash mismatch")
    require(digest(ROOT / "scripts/audit_log_resume.py") == reference["source_sha256"], "Historical audit source hash mismatch")
    for relative, expected in manifest["source_sha256"].items():
        require(digest(folder / "source" / relative) == expected, f"Snapshot mismatch: {relative}")
    by_name = {trial["name"]: trial for trial in reference["trials"]}
    trials = [audit_trial(folder, record, by_name[record["name"]]) for record in records]
    groups = {}
    for scenario in ("same", "relocated"):
        groups[scenario] = {}
        for mode in ("baseline", "brief"):
            rows = [t for t in trials if t["scenario"] == scenario and t["mode"] == mode]
            group = {"trials": len(rows),
                     **{key: sum(t[key] for t in rows) for key in
                        ("total_tokens", "tokens_to_first_query", "later_tokens")},
                     "model_calls": sum(len(t["api_calls"]) for t in rows),
                     "post_query_actions": dict(Counter(a["category"] for t in rows
                                                        for a in t["actions"] if a["phase"] == AFTER))}
            for key in ("total_tokens", "tokens_to_first_query", "later_tokens"):
                require(group[key] == reference["groups"][scenario][mode][key], "Group total mismatch")
            groups[scenario][mode] = group
    return {"created_at": datetime.now(timezone.utc).isoformat(),
            "scope": "Retrospective manual-rule audit: one synthetic log task, one shared checkpoint, 12 resumed trials; no model calls.",
            "model": {"model": manifest["model"]["model"],
                      "enable_thinking": manifest["model"]["enable_thinking"],
                      "temperature": manifest["temperature"]},
            "cost_definition": "API-returned prompt plus completion tokens, not currency. Cached prompt tokens remain in totals. Notification/history tokens remain included; no marginal notice-token or per-action causal cost estimate.",
            "phase_definition": "All API responses through the first successful query result, then all later responses. --help is exploration. A selecting response precedes its tool result, and its input includes earlier history.",
            "classification_scope": "Task-specific descriptive rules plus nine manually reviewed exact Python bodies. ls/find purpose remains uncertain. Unknown/compound actions are explicitly marked; none are automatically deemed waste.",
            "source_folder": str(folder), "analysis_source_sha256": digest(Path(__file__)),
            "input_hashes": {name: digest(folder / name) for name in
                             ("manifest.json", "results.json", "phase_audit.json")},
            "snapshot_hashes_verified": len(manifest["source_sha256"]),
            "all_consistency_checks_passed": True, "groups": groups, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New JSON path; existing files are refused")
    args = parser.parse_args()
    folder, output = args.folder.resolve(), args.out.resolve()
    require(not output.is_relative_to(folder), "Output must be outside the historical evidence directory")
    require(not output.exists(), f"Refusing to overwrite {output}")
    result = analyze(folder)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"output": str(output), "groups": result["groups"],
                      "all_consistency_checks_passed": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
