"""Trace-based diagnostics for the frozen public-document replication."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import ownership_eval, partial, pilot


SPAN = re.compile(r"^([^\n]+?) \[lines (\d+)-(\d+)\]", re.M)
TOOL_RESULT = "Workspace tool result:\n"


def evidence_locations(task):
    locations = defaultdict(list)
    for filename, source in task["files"].items():
        ends = list(accumulate(map(len, source.splitlines(keepends=True))))
        for marker in task["support"]:
            for match in re.finditer(re.escape(marker), source):
                first = bisect_right(ends, match.start()) + 1
                last = bisect_right(ends, match.end() - 1) + 1
                locations[marker].append((filename, first, last))
    return locations


def visible_support(wire, task, locations):
    excerpts = [row["content"].removeprefix(TOOL_RESULT) for row in wire
                if row["role"] == "user" and row["content"].startswith(TOOL_RESULT)]
    ranges = [(path, int(start), int(end)) for text in excerpts for path, start, end in SPAN.findall(text)]
    missing = [marker for marker in task["support"] if not any(marker in text for text in excerpts)]
    boundary = []
    for marker in missing:
        for filename, first, last in locations[marker]:
            for path, start, end in ranges:
                crosses_edge = first < start <= last or first <= end < last
                near_edge = 0 < first - end <= 3 or 0 < start - last <= 3
                if path == filename and (crosses_edge or near_edge):
                    boundary.append({"marker": marker, "file": filename, "evidence": [first, last],
                                     "observed": [start, end]})
    return {"missing_markers": missing, "near_excerpt_boundary": boundary, "observed_ranges": ranges}


def read_trace(folder, count):
    native = pilot.native
    wires, actions = [], []
    for number in range(1, count + 1):
        call = folder / f"call-{number}"
        request = native.load(call / "requests.jsonl")
        raw = native.load(call / "responses.jsonl")["raw_response"]
        answer = native._strict_json(raw)["choices"][0]["message"]["content"]
        wires.append(request["payload"]["messages"])
        actions.append(native._strict_json(answer))
    return wires, actions


def replay_failure(task, arm, wires, actions, locations):
    result = {}
    with TemporaryDirectory(prefix="concord-structure-failure-") as directory:
        for candidate in ownership_eval.ARMS:
            observed = []

            def chat(messages, tools):
                observed.append(partial.wire_messages(messages))
                action = partial.action(actions[len(observed) - 1], len(observed))
                return pilot.LLMResponse("", [action], usage=pilot.TokenUsage(0, 0, 0))

            ownership_eval.run_trial(task, candidate, Path(directory) / candidate, chat)
            if len(observed) != len(actions) or (candidate == arm and observed != wires):
                raise ValueError("Recorded trajectory differs from offline replay: " + task["id"])
            result[candidate] = visible_support(observed[-1], task, locations)
    return result


def analyze(folder):
    native = pilot.native
    _, tasks = pilot.load_frozen(folder)
    task_by_id = {task["id"]: task for task in tasks}
    summary = native.load(folder / "summary.json")
    counts = defaultdict(Counter)
    traces = []
    for row in summary["trials"]:
        task = task_by_id[row["project"]]
        arm = row["arm"]
        result_folder = folder / "trials" / f"{task['id']}--{arm}"
        wires, actions = read_trace(result_folder, row["requests"])
        locations = evidence_locations(task)
        visible = visible_support(wires[-1], task, locations)
        reads = sum(action["action"] in ("grep", "read_file") for action in actions)
        for key in (task["category"], "all"):
            counts[arm, key].update(
                runs=1, correct=int(row["correct"]), tokens=row["tokens"]["total_tokens"], reads=reads,
                requests=row["requests"], projected=row["projected_requests"],
                wrong_alternative=int(row["known_wrong_answer"]),
                no_read=int(reads == 0), marked_support_complete=int(not visible["missing_markers"]),
            )
        trace = {"id": task["id"], "project": task["source_project"], "arm": arm, "category": task["category"],
                 "correct": row["correct"], "answer": row["answer"], "gold": row["gold"], "stop": row["stop"],
                 "actions": actions, "visible_support": visible}
        if not row["correct"]:
            trace["same_actions_replay"] = replay_failure(task, arm, wires, actions, locations)
        traces.append(trace)
    grouped = [{"arm": arm, "category": category, **totals} for (arm, category), totals in sorted(counts.items())]
    native.save(folder / "trace-analysis.json", {"totals": grouped, "traces": traces,
                "boundary_definition": "A missing exact evidence marker crossing, or within three lines of, an observed range. "
                "This is a diagnostic for manual review and does not establish that a marker caused an answer."})
    for row in grouped:
        print(row)
    for row in traces:
        if not row["correct"]:
            print(row["id"], row["arm"], repr(row["answer"]), "expected", repr(row["gold"]), row["stop"],
                  "missing", len(row["visible_support"]["missing_markers"]),
                  "near boundary", len(row["visible_support"]["near_excerpt_boundary"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    analyze(cli.parse_args().folder.resolve())
