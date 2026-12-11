"""Audit frozen original ACM trajectories without model calls or label access.

The public ``reconstruct_trace`` returns original natural memory operations for
shadow replay. Their dynamic inputs follow the inspected upstream serializers;
this is NOT a reconstruction of unrecorded provider requests or model settings.
Reported aggregate usage is retained separately from unknown complete usage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
from typing import Any


MEMORY_TOOLS = {"manage_context", "query_memory"}
FORBIDDEN_FIELDS = {"correct_answer", "answer", "final_answer", "confidence"}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _args(call: dict) -> dict:
    value = call["function"]["arguments"]
    result = json.loads(value) if isinstance(value, str) else value
    _require(isinstance(result, dict), "Tool arguments must be an object")
    return result


def reconstruct_trace(data: dict) -> dict:
    """Reconstruct each recorded archive and natural LLM-backed memory call.

    No answer/rating/teacher fields are read. Returned ``recorded_output`` is the
    observed tool feedback, not the unrecorded raw model response. A query_memory
    node depends on its archived messages, not on the associated summary text.
    Unknown source versions/provider settings remain explicitly unverified.
    """
    raw, final = data["raw_history"], data["history"]
    _require(len(raw) >= 2 and [x["role"] for x in raw[:2]] == ["system", "user"],
             "Expected original system/user start; resumed traces are unsupported")
    question = raw[1]["content"]
    _require(isinstance(question, str), "Original user content must be text")
    memops = data["mem_operations"]
    summary_ops = [x for x in memops if x["tool"] == "manage_context"]
    summaries = {x["summary_id"]: x for x in summary_ops}
    _require(len(summaries) == len(summary_ops), "Repeated summary IDs in mem_operations")
    calls: dict[str, dict] = {}
    outputs: set[str] = set()
    live: list[int] = []
    boundary = 2
    archives: dict[Any, dict] = {}
    nodes: list[dict] = []
    node_by_output: dict[int, str] = {}
    observed_memops: list[dict] = []
    tool_events: list[dict] = []
    counts: Counter = Counter()

    for index, message in enumerate(raw):
        for call in message.get("tool_calls", []):
            cid = call["id"]
            _require(cid not in calls, "Duplicate tool-call ID in raw history")
            args = _args(call)
            name = call["function"]["name"]
            calls[cid] = {"assistant_index": index, "name": name, "args": args,
                          "call_index": len(calls)}
            counts[name] += 1
        if message["role"] != "tool":
            live.append(index)
            continue
        cid = message["tool_call_id"]
        _require(cid in calls and cid not in outputs, "Unknown/repeated tool output ID")
        outputs.add(cid)
        call = calls[cid]
        name, args, content = call["name"], call["args"], message["content"]
        _require(isinstance(content, str), "Tool output content must be text")
        event = {"call_index": call["call_index"], "kind": name,
                 "arguments_sha256": digest(canonical(args)),
                 "output_sha256": digest(content), "output_chars": len(content)}
        tool_events.append(event)
        archive = None
        if name == "manage_context":
            match = re.match(r"^\[summary_id: (\d+)\] ", content)
            if match:
                sid = int(match.group(1))
                _require(sid in summaries and sid not in archives, "Summary bookkeeping mismatch")
                count = summaries[sid]["compressed_message_count"]
                _require(isinstance(count, int) and count > 0, "Invalid archive message count")
                end = boundary + count
                assistant_pos = live.index(call["assistant_index"])
                _require(end in (assistant_pos, assistant_pos + 1),
                         "Recorded archive does not match an issuing-assistant boundary")
                source_indices = live[boundary:end]
                _require(len(source_indices) == count, "Truncated archive range")
                messages = [raw[i] for i in source_indices]
                archive = {"source_indices": source_indices, "messages": messages,
                           "archive_version": digest(canonical(messages)), "summary_id": sid,
                           "includes_issuing_assistant": end == assistant_pos + 1}
                archives[sid] = archive
                dynamic_input = {"question": question, "conversation": "\n\n".join(
                    f"[{m.get('role', '?')}] {m.get('content', '') or ''}" for m in messages)}
                op = {"tool": name, "summary_id": sid, "compressed_message_count": count}
                observed_memops.append(op)
                del live[boundary:end]
                params = {"summary_id": sid}
            else:
                _require(content.startswith("Error:"), "Unrecognized manage_context feedback")
        elif name == "query_memory":
            match = re.match(r"^\[query_memory: summary_id=(.*?)\]\n\n", content)
            if match:
                sid = args["summary_id"]
                # Filenames stringify IDs. Resolve that exact textual identity,
                # without accepting a missing archive or synthesizing its text.
                matches = [x for k, x in archives.items() if str(k) == str(sid)]
                _require(len(matches) == 1, "Successful query_memory has no unique archive")
                archive = matches[0]
                query = args["query"]
                _require(isinstance(query, str) and query != "", "Invalid memory query")
                _require(match.group(1) == str(sid), "Memory feedback ID differs from arguments")
                dynamic_input = {"summary_id": sid, "query": query, "history": "\n".join(
                    f"[{m.get('role', '?')}] {m.get('content', '')}"
                    for m in archive["messages"])}
                params = {"summary_id": sid, "query": query}
                observed_memops.append({"tool": name, **params})
            else:
                _require(content.startswith("Error:"), "Unrecognized query_memory feedback")
        if archive is not None:
            node_id = f"{name}/{len(nodes)}"
            input_text = canonical(dynamic_input)
            nodes.append({"node_id": node_id, "kind": name,
                          "call_index": call["call_index"], "raw_message_index": index,
                          "dependency_input_text": input_text,
                          "dependency_input_sha256": digest(input_text),
                          "recorded_output": content,
                          "archive_version": archive["archive_version"],
                          "archive_id": f"archive/{archive['summary_id']}",
                          "operation_params": params,
                          "upstream_node_ids": [node_by_output[i] for i in archive["source_indices"]
                                                if i in node_by_output],
                          "provider_usage": None,
                          "provider_request_verified": False})
            node_by_output[index] = node_id
        live.append(index)
        if name == "manage_context" and archive is not None:
            boundary = len(live)

    _require([raw[i] for i in live] == final, "Reconstructed live history differs from recorded history")
    _require(observed_memops == memops, "Memory operation order/details differ from recorded log")
    _require(dict(counts) == data["tool_call_counts"], "Tool call counts differ from raw history")
    _require(outputs == set(calls), "Missing tool output; complete invocation audit unavailable")
    return {"natural_llm_nodes": nodes, "tool_events": tool_events,
            "archives": [{"summary_id": a["summary_id"], "archive_version": a["archive_version"],
                          "source_raw_indices": a["source_indices"],
                          "message_count": len(a["source_indices"]),
                          "includes_issuing_assistant": a["includes_issuing_assistant"]}
                         for a in archives.values()],
            "reconstructed_final_history_exact": True, "tool_call_counts": dict(counts),
            "raw_message_count": len(raw), "live_message_count": len(final)}


def _repeats(events: list[dict], keys: tuple[str, ...]) -> list[list[int]]:
    groups: dict[tuple, list[int]] = {}
    for e in events:
        key = tuple(e[k] for k in keys)
        groups.setdefault(key, []).append(e["call_index"])
    return [g for g in groups.values() if len(g) > 1]


def audit_trace(data: dict) -> dict:
    rebuilt = reconstruct_trace(data)
    nodes = rebuilt.pop("natural_llm_nodes")
    tools = rebuilt.pop("tool_events")
    eligibility_reasons = []
    for key, expected in (("min_turns", 0), ("suppressed_answer_count", 0), ("continue_mode", False)):
        if key not in data:
            eligibility_reasons.append(f"missing_{key}")
        elif data[key] != expected:
            eligibility_reasons.append(f"nondefault_{key}")
    usage = data.get("usage")
    if usage is not None:
        _require(all(isinstance(usage.get(k), int) and usage[k] >= 0
                     for k in ("input_tokens", "output_tokens", "total_tokens")),
                 "Malformed reported aggregate usage")
        _require(usage["input_tokens"] + usage["output_tokens"] == usage["total_tokens"],
                 "Reported usage arithmetic mismatch")
    repeated_nodes = _repeats(nodes, ("kind", "dependency_input_sha256"))
    repeated_tools = _repeats(tools, ("kind", "arguments_sha256"))
    identical_outputs = _repeats(tools, ("kind", "arguments_sha256", "output_sha256"))
    memory_counts = Counter(n["kind"] for n in nodes)
    reasons = ["No per-provider request/response usage ledger in released trace",
               "Summarizer model configuration and historical prompt/operator revision not recorded"]
    if usage is None:
        reasons.append("Aggregate usage field absent; no zero substitution")
    if nodes:
        reasons.append("Inspected upstream runner aggregate omits memory-tool subcalls; retry count unknown")
    out = {**rebuilt, "recorded_turns": data["num_turns"],
           "recorded_status": data["status"],
           "natural_length_eligible": not eligibility_reasons,
           "natural_length_ineligibility_reasons": eligibility_reasons,
           "forced_continuation_fields": {k: data.get(k) for k in
                                          ("min_turns", "suppressed_answer_count", "continue_mode")},
           "reported_aggregate_usage_unverified": usage,
           "complete_workflow_usage": None, "complete_workflow_usage_missing_reasons": reasons,
           "verified_exact_provider_request_repeat_count": None,
           "memory_provider_operations_minimum": len(nodes),
           "memory_tool_success_counts": dict(memory_counts),
           "memory_tool_error_counts": {k: rebuilt["tool_call_counts"].get(k, 0) - memory_counts[k]
                                        for k in sorted(MEMORY_TOOLS)},
           "repeated_memory_dependency_input_groups": repeated_nodes,
           "repeated_memory_dependency_input_excess_calls": sum(len(x)-1 for x in repeated_nodes),
           "repeated_tool_argument_groups": repeated_tools,
           "repeated_tool_argument_excess_calls": sum(len(x)-1 for x in repeated_tools),
           "same_tool_argument_and_output_groups": identical_outputs,
           "same_tool_argument_and_output_excess_calls": sum(len(x)-1 for x in identical_outputs),
           "observed_external_source_update_events": None,
           "external_source_update_reason": "Read-only search corpus; no source revision/change log recorded",
           "natural_llm_nodes": [{k: v for k, v in n.items()
                                  if k not in ("dependency_input_text", "recorded_output", "operation_params")}
                                 | {"dependency_input_chars": len(n["dependency_input_text"]),
                                    "recorded_output_sha256": digest(n["recorded_output"]),
                                    "recorded_output_chars": len(n["recorded_output"]),
                                    "operation_params_sha256": digest(canonical(n["operation_params"]))}
                                 for n in nodes]}
    return out


def run(directory: Path, output: Path) -> dict:
    completion = json.loads((directory / "download-summary.json").read_text())
    protocol_path = directory / "sample-protocol.json"
    protocol = json.loads(protocol_path.read_text())
    listing_path = directory / "listing.json"
    listing = json.loads(listing_path.read_text())
    _require(digest(listing_path.read_bytes()) == protocol["listing_sha256"], "Listing hash mismatch")
    candidates = [x for x in listing if x["type"] == "file"
                  and re.fullmatch(r"memtool/run1/run_\d+\.json", x["path"])]
    selected = sorted(candidates, key=lambda x: digest(protocol["seed"] + ":" + x["path"]))[:24]
    _require(protocol["selected"] == selected and len(selected) == 24, "Frozen selection mismatch")
    _require(completion["status"] == "completed" and completion["files"] == 24,
             "Audit requires all 24 frozen downloads")
    downloads_path = directory / "downloads.jsonl"
    records = [json.loads(x) for x in downloads_path.read_text().splitlines()]
    _require(len(records) == 24, "Download manifest count mismatch")
    traces = []
    for selected_item, record in zip(selected, records):
        _require(record["remote_path"] == selected_item["path"], "Download manifest order mismatch")
        path = directory / "raw" / Path(record["remote_path"]).name
        body = path.read_bytes()
        _require(digest(body) == record["sha256"] and len(body) == selected_item["size"],
                 f"Downloaded source verification failed: {path}")
        data = json.loads(body)
        trace = audit_trace(data)
        # A label substitution is a direct audit of label noninterference.
        altered = {**data, **{k: {"audit_poison": True} for k in FORBIDDEN_FIELDS}}
        _require(trace == audit_trace(altered), "Label fields influenced audit output")
        traces.append({"source_path": str(path), "remote_path": record["remote_path"],
                       "source_sha256": record["sha256"], **trace})
    turns = [t["recorded_turns"] for t in traces]
    counts = Counter()
    successes = Counter()
    for t in traces:
        counts.update(t["tool_call_counts"])
        successes.update(t["memory_tool_success_counts"])
    summary = {"traces": len(traces), "natural_length_eligible": sum(t["natural_length_eligible"] for t in traces),
               "turns": {"minimum": min(turns), "median": statistics.median(turns),
                         "maximum": max(turns), "total": sum(turns)},
               "traces_at_least_20_turns": sum(n >= 20 for n in turns),
               "tool_call_counts": dict(counts), "memory_tool_success_counts": dict(successes),
               "memory_provider_operations_minimum": sum(successes.values()),
               "traces_with_memory_provider_operations": sum(t["memory_provider_operations_minimum"] > 0 for t in traces),
               "reconstructed_final_histories_exact": sum(t["reconstructed_final_history_exact"] for t in traces),
               "repeated_memory_dependency_input_excess_calls": sum(t["repeated_memory_dependency_input_excess_calls"] for t in traces),
               "repeated_tool_argument_excess_calls": sum(t["repeated_tool_argument_excess_calls"] for t in traces),
               "same_tool_argument_and_output_excess_calls": sum(t["same_tool_argument_and_output_excess_calls"] for t in traces),
               "derived_dependency_edges": sum(len(n["upstream_node_ids"]) for t in traces for n in t["natural_llm_nodes"]),
               "verified_exact_provider_request_repeat_count": None,
               "complete_workflow_usage": None, "token_savings": None, "accuracy": None,
               "new_model_calls": 0, "label_noninterference_checks": len(traces),
               "limitations": ["Original ACM traces, not live Concord baseline runs",
                               "Recorded dynamic-input repeat candidates are not verified full provider requests",
                               "Memory tools already existed; no summaries or repeated steps were added",
                               "Recorded aggregate usage is not a complete provider usage ledger",
                               "No source update or result-driven rebuild intervention recorded",
                               "No outcome labels inspected, evaluated, or used for selection"]}
    manifest = {"protocol_sha256": digest(protocol_path.read_bytes()),
                "downloads_manifest_sha256": digest(downloads_path.read_bytes()),
                "repository": protocol["repository"], "revision": protocol["revision"],
                "audit_source_sha256": digest(Path(__file__).read_bytes()),
                "upstream_inspected_source_sha256": {str(p): digest(p.read_bytes()) for p in
                    [Path("reproductions/acm/upstream/src/runner.py"),
                     Path("reproductions/acm/upstream/src/history.py"),
                     Path("reproductions/acm/upstream/src/client.py")]}}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("summary.json", summary), ("traces.json", traces), ("manifest.json", manifest)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.directory, args.output), ensure_ascii=False, indent=2))
