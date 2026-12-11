"""Read existing provider payloads without new API calls or content disclosure.

Measures bytes, NOT tokenizer estimates. Repeated transmission across requests
is kept separate from duplicate observations within one request. Neither is a
claim that the content can safely be omitted.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def analyze_trial(folder):
    requests = load_lines(folder / "requests.jsonl")
    responses = load_lines(folder / "responses.jsonl")
    if len(requests) != len(responses):
        raise ValueError(f"Unpaired existing trial: {folder.name}")
    prior_observations = set()
    versions = {}
    request_rows = []
    totals = Counter()
    for request, response in zip(requests, responses, strict=True):
        if request["request_number"] != response["request_number"]:
            raise ValueError("Request/response order mismatch")
        usage = response["response"]["usage"]
        for field in ["prompt_tokens", "completion_tokens", "total_tokens"]:
            value = usage[field]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"Missing or invalid usage: {field}")
            totals[field] += value
        totals["cached_input_tokens"] += usage["prompt_tokens_details"]["cached_tokens"]
        calls, within_request = {}, set()
        counts = Counter()
        for message in request["payload"]["messages"]:
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise TypeError("Only text payloads are supported by this scanner")
            if isinstance(content, str):
                counts["message_content_utf8_bytes"] += len(content.encode())
            for call in message.get("tool_calls", []):
                f = call["function"]
                args = json.loads(f["arguments"])
                calls[call["id"]] = (f["name"], json.dumps(args, sort_keys=True, ensure_ascii=False))
            if message["role"] != "tool":
                continue
            call_id = message["tool_call_id"]
            tool_identity = calls[call_id]  # Missing provenance is an error.
            if not isinstance(content, str):
                raise TypeError("Tool result must contain text")
            size = len(content.encode())
            content_hash = sha(content.encode())
            key = (call_id, content_hash)
            same_call = (*tool_identity, content_hash)
            counts["tool_result_occurrences"] += 1
            counts["tool_result_utf8_bytes"] += size
            if key in prior_observations:
                counts["carried_tool_result_utf8_bytes"] += size
            if same_call in within_request:
                counts["duplicate_within_request_utf8_bytes"] += size
                counts["duplicate_within_request_count"] += 1
            within_request.add(same_call)
            prior_observations.add(key)
            versions.setdefault(call_id, set()).add(content_hash)
        row = {"request_number": request["request_number"], **counts,
               "actual_prompt_tokens": usage["prompt_tokens"],
               "actual_output_tokens": usage["completion_tokens"],
               "actual_cached_input_tokens": usage["prompt_tokens_details"]["cached_tokens"]}
        request_rows.append(row)
        totals.update(counts)
    return {"trial": folder.name, "requests": len(requests), "totals": dict(totals),
            "in_place_updated_tool_ids": sum(len(v) > 1 for v in versions.values()),
            "request_breakdown": request_rows,
            "input_file_sha256": {name: sha((folder / name).read_bytes())
                                  for name in ["requests.jsonl", "responses.jsonl"]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    folders = sorted(args.trials.glob("*--block_context"))
    if not folders:
        raise ValueError("No Concord trial folders found")
    trials = [analyze_trial(folder) for folder in folders]
    aggregate = Counter()
    for trial in trials:
        aggregate.update(trial["totals"])
    # Counter omits absent events; expose those as measured zero counts.
    for key in ["duplicate_within_request_count", "duplicate_within_request_utf8_bytes"]:
        aggregate.setdefault(key, 0)
    aggregate["uncached_input_tokens"] = aggregate["prompt_tokens"] - aggregate["cached_input_tokens"]
    result = {"status": "completed", "scope": "two existing Concord migration trajectories",
              "new_model_calls": 0, "new_provider_tokens": 0,
              "aggregate": dict(aggregate), "trials": trials,
              "limitations": [
                  "UTF-8 bytes are not tokens; message wrappers and tool schemas are excluded from byte totals.",
                  "Carried content includes legitimately needed evidence and cached input; it is not avoidable-token count.",
                  "Exact-duplicate detection requires identical tool name, arguments and full result in one request.",
                  "No partial, semantic, cross-tool or cross-version redundancy is inferred.",
                  "No prompts are modified and no new model behavior or accuracy is measured.",
              ]}
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"aggregate": dict(aggregate),
                      "requests": sum(t["requests"] for t in trials),
                      "updated_observation_ids": sum(t["in_place_updated_tool_ids"] for t in trials)}, indent=2))


if __name__ == "__main__":
    main()
