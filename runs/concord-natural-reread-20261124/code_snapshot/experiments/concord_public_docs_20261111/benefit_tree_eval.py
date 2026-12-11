"""Run the simplified tree on the frozen public-document comparison."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, ownership_eval, partial, pilot, structure_analysis, tree_simplified


ROOT = benefit_eval.ROOT
REFERENCE = ROOT / "runs/concord-benefit-20261111-combined-v1"
NATIVE = pilot.native
REFERENCE_FILES = ("protocol.json", "summary.json", "audit.json", "sources.json")


def run_trial(task, arm, root, chat):
    with patch.object(benefit_eval.simplified, "Projection", tree_simplified.Projection):
        return benefit_eval.run_trial(task, arm, root, chat)


def score(task, arm, result, records, usage):
    row = benefit_eval.score(task, arm, result, records, usage)
    row.update(grouped_requests=sum(record.get("grouped_selections", 0) > 0 for record in records),
               branch_exclusion_requests=sum(record.get("branch_exclusions", 0) > 0 for record in records))
    return row


def preflight(tasks):
    rows = NATIVE.load(REFERENCE / "summary.json")["trials"]
    requests = {(row["project"], row["arm"]): row["requests"] for row in rows}
    diagnostics = []
    with TemporaryDirectory(prefix="concord-benefit-tree-") as directory:
        for task in tasks:
            task_id = task["id"]
            controls = {}
            locations = structure_analysis.evidence_locations(task)
            for arm in benefit_eval.ARMS:
                count = requests[task_id, arm]
                folder = REFERENCE / "trials" / f"{task_id}--{arm}"
                wires, actions = structure_analysis.read_trace(folder, count)
                captured = []

                def replay_chat(messages, _tools):
                    captured.append(partial.wire_messages(messages))
                    call = partial.action(actions[len(captured) - 1], len(captured))
                    return pilot.LLMResponse("", [call], usage=pilot.TokenUsage(0, 0, 0))

                _, records = run_trial(task, arm, Path(directory) / folder.name, replay_chat)
                actual = NATIVE.load(folder / "result.json")["records"][0]
                if captured != wires or records[0]["native_hash"] != actual["native_hash"]:
                    raise ValueError("Archived control input changed: " + folder.name)
                controls[arm] = wires[0], actual

            captured = []

            def tree_chat(messages, _tools):
                captured.append(partial.wire_messages(messages))
                call = partial.action({"action": "answer", "path": None, "text": "offline", "range": None}, 1)
                return pilot.LLMResponse("", [call], usage=pilot.TokenUsage(0, 0, 0))

            _, (record,) = run_trial(task, "tree", Path(directory) / f"{task_id}--tree", tree_chat)
            wire, = captured
            stock, shared = controls["stock"]
            edited = set(record.get("edited_older_reads", ()))
            latest_index = max(index for index, message in enumerate(stock)
                               if message["content"].startswith(structure_analysis.TOOL_RESULT))
            if (record["native_hash"] != shared["native_hash"] or latest_index in edited or
                any(a != b for i, (a, b) in enumerate(zip(stock, wire, strict=True)) if i not in edited) or
                record.get("charged_bytes", 0) > benefit_eval.simplified.BUDGET or
                (task["category"] == "control" and stock != wire)):
                raise ValueError("Tree changed shared inputs or exceeded the budget: " + task_id)
            controls["tree"] = wire, record
            arms = {}
            for arm, (messages, info) in controls.items():
                if info["native_hash"] != shared["native_hash"] or messages[latest_index] != stock[latest_index]:
                    raise ValueError("Controls do not share the original read history: " + task_id)
                arms[arm] = {
                    "native_hash": info["native_hash"], "latest_hash": pilot.digest(messages[latest_index]["content"]),
                    "input_bytes": len(pilot.canonical(messages)), "projected": info["changed_projection"],
                    "bindings": info["bindings"], "branch_exclusions": info.get("branch_exclusions", 0),
                    "grouped_selections": info.get("grouped_selections", 0),
                    "missing_markers": structure_analysis.visible_support(messages, task, locations)["missing_markers"],
                }
            diagnostics.append({"id": task_id, "category": task["category"], "source_project": task["source_project"],
                                "arms": arms})
    return {"cases": diagnostics, "control_requests_exactly_replayed": sum(requests.values()), "new_model_requests": 0}


def prepare(output):
    protocol, tasks = pilot.load_frozen(REFERENCE)
    audit = NATIVE.load(REFERENCE / "audit.json")
    if audit["status"] != "passed" or audit["trials"] != 2 * len(tasks):
        raise ValueError("Archived controls must pass the complete replay audit")
    diagnostics = preflight(tasks)
    code = dict(protocol["source_hashes"])
    for path in (Path(__file__), Path(tree_simplified.__file__)):
        code[str(path.resolve().relative_to(ROOT))] = NATIVE.sha(path)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("tasks.json", "sources.json"):
        (output / name).write_bytes((REFERENCE / name).read_bytes())
    for name, expected in code.items():
        source = ROOT / name
        if NATIVE.sha(source) != expected:
            raise ValueError("Experiment source changed during preparation: " + name)
        destination = output / "code_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    NATIVE.save(output / "protocol.json", {
        **protocol, "source_hashes": code,
        "trials": [{"project": index, "arm": "tree"} for index in range(len(tasks))],
        "max_requests": len(tasks) * ownership_eval.MAX_EVENTS, "budget_guard": protocol["budget_guard"] // 2,
        "arms": {"tree": "Branch grouping and observed heading binding, using only previously read evidence"},
        "reference_run": REFERENCE.name,
        "reference_sha256": {name: NATIVE.sha(REFERENCE / name) for name in REFERENCE_FILES},
        "scope": protocol["scope"] + " Tree is a new live batch. Stock and flat are historical live controls.",
    })
    NATIVE.save(output / "offline-preflight.json", diagnostics)
    print(f"Frozen {len(tasks)} tree trials and verified {diagnostics['control_requests_exactly_replayed']} archived requests",
          flush=True)


def compare(output):
    protocol, tasks = pilot.load_frozen(output)
    for name, expected in protocol["reference_sha256"].items():
        if NATIVE.sha(REFERENCE / name) != expected:
            raise ValueError("Archived comparison changed: " + name)
    if NATIVE.load(output / "audit.json")["status"] != "passed":
        raise ValueError("Tree audit must pass before comparison")
    rows = NATIVE.load(REFERENCE / "summary.json")["trials"] + NATIVE.load(output / "summary.json")["trials"]
    arms = {"stock": "stock", "flat": "simplified", "tree": "tree"}
    by_trial = {(row["project"], row["arm"]): row for row in rows}
    pairs = [{"id": task["id"], "category": task["category"], "source_project": task["source_project"],
              "arms": {name: by_trial[task["id"], arm] for name, arm in arms.items()}} for task in tasks]

    def totals(subset):
        return {name: {"correct": sum(pair["arms"][name]["correct"] for pair in subset), "tasks": len(subset),
                       "total_tokens": sum(pair["arms"][name]["tokens"]["total_tokens"] for pair in subset),
                       "followup_reads": sum(pair["arms"][name]["followup_reads"] for pair in subset)} for name in arms}

    NATIVE.save(output / "comparison.json", {"overall": totals(pairs), "pairs": pairs,
        "by_category": {category: totals([pair for pair in pairs if pair["category"] == category])
                        for category in ("core", "adjacent", "control")},
        "by_project": {project: totals([pair for pair in pairs if pair["source_project"] == project])
                       for project in benefit_eval.PROJECTS},
        "metric_scope": "All live post-seed model requests including follow-up reads. Controls were run separately."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "live", "audit", "compare"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "compare":
        compare(output)
    else:
        with patch.multiple(pilot, ARMS=("tree",), SCHEMA=partial.SCHEMA, action=partial.action,
                            serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
            pilot.run(output, replay=args.command == "audit")
