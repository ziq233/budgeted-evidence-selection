"""Count phases from tool results; --help is a check, not a completed query."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.compare_environment_resume import digest, events_for_segment, read, save


def audit(folder):
    records = read(folder / "results.json")
    result = {"source_sha256": digest(Path(__file__)), "results_sha256": digest(folder / "results.json"),
              "definition": "First successful query requires real query_errors.py stdout confirming incident_summary.json; --help is excluded",
              "trials": [], "groups": {}}
    for record in records:
        tokens = 0
        first_tokens = first_time = None
        pre, post, repeat_queries, failures = [], [], 0, 0
        for event in events_for_segment(folder / record["name"]):
            if event["kind"] == "model_response":
                tokens += event["usage"]["total_tokens"]
            if event["kind"] != "tool_result":
                continue
            output = event["result"]
            failures += int(not output["ok"])
            argv = output.get("executed_argv", [])
            query = (len(argv) >= 2 and Path(argv[0]).name.startswith("python")
                     and Path(argv[1]).name == "query_errors.py"
                     and "--help" not in argv and "-h" not in argv)
            if query and output["ok"]:
                confirmation = json.loads(output["stdout"])
                if confirmation.get("output") != "incident_summary.json":
                    raise ValueError("Query did not confirm expected output")
                if first_tokens is None:
                    first_tokens, first_time = tokens, event["segment_elapsed_seconds"]
                else:
                    repeat_queries += 1
            elif not query:
                function = event["call"]["function"]
                (pre if first_tokens is None else post).append({
                    "tool": function["name"], "args": json.loads(function["arguments"]), "ok": output["ok"]})
        if tokens != record["usage"]["total_tokens"]:
            raise ValueError("Raw phase token accounting mismatch")
        result["trials"].append({"name": record["name"], "scenario": record["scenario"],
            "mode": record["mode"], "total_tokens": tokens, "tokens_to_first_query": first_tokens,
            "later_tokens": tokens - first_tokens if first_tokens is not None else None,
            "first_query_seconds": first_time, "pre_query_checks": pre, "post_query_checks": post,
            "repeat_queries": repeat_queries, "tool_errors": failures,
            "events_sha256": digest(folder / record["name"] / "events.jsonl")})
    for scenario in ("same", "relocated"):
        result["groups"][scenario] = {}
        for mode in ("baseline", "brief"):
            rows = [r for r in result["trials"] if r["scenario"] == scenario and r["mode"] == mode]
            completed = [r for r in rows if r["tokens_to_first_query"] is not None]
            result["groups"][scenario][mode] = {
                "total_tokens": sum(r["total_tokens"] for r in rows), "queries_completed": len(completed),
                "tokens_to_first_query": sum(r["tokens_to_first_query"] for r in completed),
                "later_tokens": sum(r["later_tokens"] for r in completed),
                "pre_query_checks": sum(len(r["pre_query_checks"]) for r in rows),
                "post_query_checks": sum(len(r["post_query_checks"]) for r in rows),
                "repeat_queries": sum(r["repeat_queries"] for r in rows),
                "tool_errors": sum(r["tool_errors"] for r in rows)}
    save(folder / "phase_audit.json", result)
    print(json.dumps(result["groups"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder.resolve())
