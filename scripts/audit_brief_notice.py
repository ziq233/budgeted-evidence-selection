"""Offline phase accounting for a completed brief-notice study; no model calls."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.compare_environment_resume import digest, events_for_segment, read, save


def audit(folder):
    results = read(folder / "results.json")
    output = {"source_sha256": digest(Path(__file__)), "results_sha256": digest(folder / "results.json"),
              "definition": "Tokens through the model call that first successfully runs write_report.py, excluding later output verification and final reply",
              "trials": [], "groups": {}}
    for row in results:
        target = folder / row["name"]
        tokens, calls, report_seen = 0, 0, False
        before = []
        for event in events_for_segment(target):
            if event["kind"] == "model_response":
                tokens += event["usage"]["total_tokens"]
                calls += 1
            elif event["kind"] == "tool_result":
                argv = event["result"].get("executed_argv", [])
                if len(argv) == 2 and argv[1] == "write_report.py" and event["result"]["ok"]:
                    report_seen = True
                    break
                before.append(event["call"]["function"])
        if not report_seen:
            raise ValueError("No successful report execution: " + row["name"])
        api = [json.loads(line) for line in (target / "resume_api.jsonl").read_text().splitlines()]
        output["trials"].append({"name": row["name"], "mode": row["mode"],
            "tokens_through_first_report": tokens, "model_calls_through_first_report": calls,
            "later_tokens": row["usage"]["total_tokens"] - tokens,
            "first_request_prompt_tokens": api[0]["response"]["usage"]["prompt_tokens"],
            "tools_before_report": before, "events_sha256": digest(target / "events.jsonl")})
    for mode in ("baseline", "brief"):
        group = [r for r in output["trials"] if r["mode"] == mode]
        output["groups"][mode] = {key: sum(r[key] for r in group) for key in (
            "tokens_through_first_report", "model_calls_through_first_report", "later_tokens")}
    save(folder / "trajectory_audit.json", output)
    print(json.dumps(output["groups"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder.resolve())
