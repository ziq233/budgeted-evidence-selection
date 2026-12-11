"""Compare free follow-up after one shared, clipped list-item observation."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import list_unit_eval, ownership_eval, partial, pilot, structure_analysis


ROOT = list_unit_eval.ROOT
ARMS = list_unit_eval.ARMS
REFERENCE = ROOT / "runs/concord-list-units-20261111-v1"


def probe_action(task):
    path, start, end = task["probe"]
    return {"action": "read_file", "path": path, "text": None,
            "range": {"start_line": start, "end_line": end}}


def run_trial(task, arm, root, chat):
    seeded = False
    read = partial.action(probe_action(task), 0)

    def seeded_chat(messages, tools):
        nonlocal seeded
        if not seeded:
            seeded = True
            return pilot.LLMResponse("", [read], usage=pilot.TokenUsage(0, 0, 0))
        return chat(messages, tools)

    with patch.object(ownership_eval, "MAX_EVENTS", ownership_eval.MAX_EVENTS + 1):
        result, records = list_unit_eval.run_trial(task, arm, root, seeded_chat)
    path, start, end = task["probe"]
    raw_slice = "".join(task["files"][path].splitlines(keepends=True)[start - 1:end])
    first, = result.events[0].tool_calls
    if first.tool_name != read.name or first.tool_args != read.arguments or first.tool_result != raw_slice:
        raise ValueError("Seeded read did not return the exact frozen source slice: " + task["id"])
    if len(records) < 2:
        raise ValueError("Seeded read never reached the model: " + task["id"])
    result.llm_call_count -= 1
    del result.events[0]
    return result, records[1:]


def score(task, arm, result, records, usage):
    row = list_unit_eval.score(task, arm, result, records, usage)
    row["seeded_read"] = task["probe"]
    row["followup_reads"] = sum(row["actions"].get(tool, 0) for tool in ("grep", "read_file"))
    row["list_items_completed_before_first_model_action"] = records[0]["list_items_completed"]
    return row


def preflight(tasks):
    diagnostics = []
    with TemporaryDirectory(prefix="concord-list-unit-seeded-") as directory:
        for task in tasks:
            locations = structure_analysis.evidence_locations(task)
            pair = {}
            for arm in ARMS:
                path, start, end = task["reads"][0]
                actions = iter((
                    {"action": "read_file", "path": path, "text": None,
                     "range": {"start_line": start, "end_line": end}},
                    {"action": "answer", "path": None, "text": "offline preflight", "range": None},
                ))
                paid_wires = []

                def chat(messages, tools):
                    paid_wires.append(partial.wire_messages(messages))
                    return pilot.LLMResponse("", [partial.action(next(actions), len(paid_wires))],
                                             usage=pilot.TokenUsage(0, 0, 0))

                result, records = run_trial(task, arm, Path(directory) / f"{task['id']}--{arm}", chat)
                row = score(task, arm, result, records, {"requests": len(paid_wires), "total_tokens": 0})
                if (result.final_answer != "offline preflight" or result.llm_call_count != 2
                        or len(records) != 2 or row["followup_reads"] != 1
                        or row["actions"] != {"read_file": 1, "answer": 1}):
                    raise ValueError("Seeded accounting preflight failed: " + task["id"])
                support = structure_analysis.visible_support(paid_wires[0], task, locations)
                pair[arm] = {"native_hash": records[0]["native_hash"],
                             "list_items_completed": records[0]["list_items_completed"], **support}
            if pair["stock"]["native_hash"] != pair["list_unit"]["native_hash"]:
                raise ValueError("First model call has different raw evidence between arms: " + task["id"])
            if len(pair["stock"]["missing_markers"]) != 1:
                raise ValueError("Seeded stock evidence must omit one marker: " + task["id"])
            diagnostics.append({"id": task["id"], "probe": task["probe"], "arms": pair})
    return diagnostics


def prepare(output):
    native = pilot.native
    original, full_tasks = pilot.load_frozen(REFERENCE)
    if list_unit_eval.parser_identity() != original["parser"]:
        raise ValueError("CommonMark parser changed since the free-search preparation")
    tasks = [task for task in full_tasks if task["category"] == "list_rule"]
    if Counter(task["source_project"] for task in tasks) != dict.fromkeys(list_unit_eval.PROJECTS, 4):
        raise ValueError("Expected the twelve frozen list-item cases")
    manifest = native.load(REFERENCE / "sources.json")
    expected = {(entry["project"], entry["file"]): entry["sha256"] for entry in manifest}
    for task in tasks:
        for name, content in task["files"].items():
            if pilot.digest(content) != expected[task["source_project"], name]:
                raise ValueError("Frozen task source differs from the archived digest: " + name)
    diagnostics = preflight(tasks)

    source = Path(__file__).resolve()
    source_hashes = {**original["source_hashes"], str(source.relative_to(ROOT)): native.sha(source)}
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "tasks.json", tasks)
    native.save(output / "sources.json", manifest)
    for name, checksum in source_hashes.items():
        payload = (ROOT / name).read_bytes()
        if pilot.sha256(payload).hexdigest() != checksum:
            raise ValueError("Frozen code changed: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(payload)
    trials = [{"project": index, "arm": arm} for index in range(len(tasks))
              for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]
    native.save(output / "protocol.json", {
        **original, "source_hashes": source_hashes, "tasks_sha256": native.sha(output / "tasks.json"),
        "trials": trials, "max_requests": len(trials) * ownership_eval.MAX_EVENTS,
        "reference_protocol_sha256": native.sha(REFERENCE / "protocol.json"),
        "scope": "The twelve frozen clipped list-item cases only. A deterministic, identical native line-range "
                 "read precedes the first paid request. Thereafter both arms have eight model events to read or answer. "
                 "Fixed sources, one run per cell.",
        "probe": "The authored clipped slice is the shared scripted read in each case. "
                 "The zero-usage scripted event is excluded from request, action and follow-up-read counts. "
                 "Its text in model context is included in provider token accounting.",
        "scoring": "Exact accepted values after casefolding and trimming quotes. Compare correctness, follow-up "
                   "grep and read_file actions, requests, and provider token usage after the common seed.",
    })
    native.save(output / "offline-preflight.json", {"cases": diagnostics, "new_model_requests": 0})
    print(f"Prepared {len(trials)} seeded trajectories from {len(tasks)} frozen questions", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "live", "audit"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
        return
    if list_unit_eval.parser_identity() != pilot.native.load(output / "protocol.json")["parser"]:
        raise ValueError("CommonMark parser changed since the seeded preparation")
    with patch.multiple(pilot, ARMS=ARMS, SCHEMA=partial.SCHEMA, action=partial.action,
                        serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
        pilot.run(output, replay=args.command == "audit")


if __name__ == "__main__":
    main()
