"""Independent, offline artifact and observed-verification audit of 20260927.

Does not call models, execute logged commands, or import experiment collectors.
The three recomputation events below were manually reviewed against their code
and successful stdout. These labels are specific to this batch, not a general
static-analysis classifier. Existing output is never overwritten.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
RECOMPUTATIONS = {
    "seed-2-relocated-r1-baseline": 29,
    "seed-2-relocated-r2-baseline": 32,
    "seed-2-relocated-r2-path_only": 29,
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(folder):
    folder = folder.resolve()
    output = folder / "independent_artifact_audit.json"
    require(not output.exists(), "Refusing to overwrite existing audit")
    manifest, results = read(folder / "manifest.json"), read(folder / "results.json")
    require(manifest["study"] == "notice_content_ablation" and
            manifest["execution_status"] == "finished" and len(results) == 16,
            "Expected complete content study")
    require(manifest["created_at"].startswith("2026-09-27"), "Manual labels belong to 20260927 only")
    evidence = {"manifest.json": digest(folder / "manifest.json"),
                "results.json": digest(folder / "results.json")}
    for relative, expected in manifest["source_sha256"].items():
        require(digest(ROOT / relative) == digest(folder / "source" / relative) == expected,
                "Frozen source changed: " + relative)
    sums = Counter()
    api_count = 0
    for path in [*(folder / (seed + "_api.jsonl") for seed in manifest["seeds"]),
                 *(folder / row["name"] / "resume_api.jsonl" for row in results)]:
        evidence[str(path.relative_to(folder))] = digest(path)
        for call in jsonl(path):
            require("error" not in call and "response" in call, "Failed API attempt")
            u = call["response"]["usage"]
            require(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], "Usage mismatch")
            sums.update({key: u[key] for key in ("total_tokens", "prompt_tokens", "completion_tokens")})
            api_count += 1
    require(sums["total_tokens"] == read(folder / "summary.json")["known_returned_tokens"], "Whole total differs")
    rows, post_counts = [], defaultdict(Counter)
    for row in results:
        name = row["name"]
        trial, seed = folder / name, folder / row["seed"]
        workspace = trial / "workspace"
        require(row["success"] is True and row["execution_status"] == "finished", "Unsuccessful trial")
        for relative, expected in row["initial_sha256"].items():
            require(digest(workspace / relative) == expected, "Input/index changed: " + name)
        index = workspace / "volumes/session/events.sqlite3"
        require(not (workspace / "index/events.sqlite3").exists(), "Old index path exists")
        require(list(workspace.rglob("*.sqlite3")) == [index], "Unexpected SQLite candidates")
        require(digest(index) == digest(seed / "workspace/index/events.sqlite3"), "Different index bytes")
        records = jsonl(workspace / "requests.jsonl")
        groups = defaultdict(list)
        for record in records:
            if record["status"] >= 500:
                groups[record["service"]].append(record["duration_ms"])
        expected = {"total_errors": sum(map(len, groups.values())), "services": [
            {"service": service, "errors": len(values), "mean_duration_ms": round(sum(values) / len(values), 2)}
            for service, values in sorted(groups.items())]}
        require(read(workspace / "incident_summary.json") == expected, "Incorrect artifact: " + name)
        package_code = "import importlib.metadata,json; print(json.dumps(sorted((d.metadata['Name'].lower(),d.version) for d in importlib.metadata.distributions())))"
        packages = json.loads(subprocess.check_output([row["python"], "-I", "-c", package_code], text=True))
        require(packages == row["packages_before"], "Package inventory changed")
        events_path = trial / "events.jsonl"
        events = jsonl(events_path)
        evidence[str(events_path.relative_to(folder))] = digest(events_path)
        evidence[str((trial / "answer.md").relative_to(folder))] = digest(trial / "answer.md")
        start = max(i for i, event in enumerate(events) if event["kind"] == "segment_started")
        query_line = None
        actions, reads, source_reads = [], [], []
        for i, event in enumerate(events, 1):
            if event["kind"] != "tool_result":
                continue
            function = event["call"]["function"]
            arguments = json.loads(function["arguments"])
            result = event["result"]
            if function["name"] == "read_file" and arguments["path"] == "requests.jsonl" and result["ok"]:
                require(result["content"] == (workspace / "requests.jsonl").read_text(), "Different source read")
                source_reads.append(i)
            if i <= start + 1:
                continue
            require(result["ok"] is True, "Tool failure")
            argv = result.get("executed_argv", [])
            if argv and Path(argv[0]).name.startswith("python"):
                require(argv[0] == row["python"], "Wrong target interpreter")
            if len(argv) > 1 and argv[1] == "query_errors.py":
                require(query_line is None and argv[2:] == ["--db", "volumes/session/events.sqlite3"], "Unexpected query")
                require(json.loads(result["stdout"])["output"] == "incident_summary.json", "No query output")
                query_line = i
                continue
            if query_line is None:
                continue
            if function["name"] == "read_file" and arguments["path"] == "incident_summary.json":
                require(json.loads(result["content"]) == expected, "Read output differs")
                reads.append(i)
                category = "business_result_read"
            elif function["name"] == "read_file" and arguments["path"] == "requests.jsonl":
                category = "business_source_read"
            elif RECOMPUTATIONS.get(name) == i:
                require(len(argv) == 3 and argv[1] == "-c" and "requests.jsonl" in argv[2]
                        and all(value in result["stdout"] for value in ("auth", "catalog", "checkout", "733.33")),
                        "Manually reviewed recomputation event differs")
                category = "business_recomputation"
            else:
                require(function["name"] == "run_command" and
                        (argv[0] == "ls" or (len(argv) == 3 and argv[1] == "-c" and "import os" in argv[2])),
                        "Unreviewed post-query action")
                category = "file_or_environment_inspection"
            post_counts[row["mode"]][category] += 1
            actions.append({"events_line": i, "category": category, "tool": function["name"], "arguments": arguments})
        require(query_line is not None and reads, "No observed result read")
        require(source_reads or name in RECOMPUTATIONS, "No observed source access for verification")
        if name in RECOMPUTATIONS:
            require(any(a["category"] == "business_recomputation" for a in actions), "Missing recomputation")
        rows.append({"name": name, "mode": row["mode"], "artifact_matches_independent_log_calculation": True,
                     "inputs_index_and_packages_unchanged": True, "query_events_line": query_line,
                     "result_read_events_lines": reads, "source_read_events_lines_including_seed": source_reads,
                     "machine_recomputation_events_line": RECOMPUTATIONS.get(name),
                     "machine_equality_assertion_observed": False, "post_query_actions": actions})
    for relative, expected in evidence.items():
        require(digest(folder / relative) == expected, "Raw record changed during audit")
    payload = {"all_checks_passed": True, "source_files_verified": len(manifest["source_sha256"]),
               "all_api_attempts": api_count, "whole_batch_usage": dict(sums), "raw_sha256": evidence,
               "audit_source_sha256": digest(Path(__file__)), "trials": rows,
               "post_query_categories": dict(post_counts), "interpretation": [
                   "All 16 trials actually read the generated JSON; source logs were read in seed/resume or recomputed.",
                   "Three observed commands independently recomputed business statistics; none automatically asserted JSON equality.",
                   "Reading records and reporting comparison is observable; it does not establish the strength of internal reasoning.",
                   "Directory listings and hashes alone are not business-result verification or proof of unchanged contents.",
                   "Expected artifacts and unchanged bytes were independently checked by this auditor after the experiment.",
                   "Post-query categories are a review of this fixed batch, not a general command analyzer."]}
    with output.open("x") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"passed": True, "trials": len(rows), "api_attempts": api_count,
                      "usage": dict(sums), "post_query_categories": dict(post_counts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
