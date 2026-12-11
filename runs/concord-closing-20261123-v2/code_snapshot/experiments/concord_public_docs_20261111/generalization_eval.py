"""Evaluate the frozen combined policy and original Concord from empty history."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, ownership_eval, partial, partial_sections, pilot, section_rank, section_rank_eval


ARMS = ("stock", "section_rank")
ROOT = benefit_eval.ROOT
NATIVE = pilot.native
REFERENCE = ROOT / "runs/concord-section-rank-20261111-v1"
SOURCES = ROOT / "runs/concord-generalization-20261113-sources"
CATEGORIES = ("ordinary", "scope", "cross")


def run_trial(task, arm, root, chat):
    with patch.object(partial_sections, "Projection", section_rank.Projection):
        return ownership_eval.run_trial(task, arm, root, chat)


def score(task, arm, result, records, usage):
    row = section_rank_eval.score(task, arm, result, records, usage)
    del row["followup_reads"]
    retrieved, repeats = set(), 0
    for event in result.events:
        for call in event.tool_calls:
            if call.tool_name in ("grep", "read_file"):
                key = (call.tool_name, pilot.canonical(call.tool_args))
                repeats += key in retrieved
                retrieved.add(key)
    row.update(retrievals=len(retrieved) + repeats, repeated_retrievals=repeats)
    return row


def load_questions():
    files, manifests, groups = defaultdict(dict), defaultdict(list), defaultdict(list)
    ids = set()
    for part in ("part-a", "part-b", "part-c"):
        directory = SOURCES / part
        fixture = NATIVE.load(directory / "manifest.json")
        for entry in fixture["sources"]:
            project, name = entry["project"], entry["file"]
            if (not re.fullmatch(r"[a-z0-9-]+", project) or Path(name).name != name or
                Path(name).suffix not in (".md", ".mdx", ".rst") or name in files[project] or
                not re.fullmatch(r"[a-f0-9]{40}", entry["commit"])):
                raise ValueError("Invalid or repeated document in manifest: " + name)
            path = directory / project / name
            if NATIVE.sha(path) != entry["sha256"]:
                raise ValueError("Public document hash changed: " + str(path))
            files[project][name] = path.read_text(encoding="utf-8")
            manifests[project].append(entry)
        for item in fixture["questions"]:
            name, project = item["id"], item["source_project"]
            if (not re.fullmatch(r"[a-z0-9-]+", name) or name in ids or not item["question"].strip() or
                item["category"] not in CATEGORIES or not item["accepted"] or
                benefit_eval.normalize(item["new"]) not in map(benefit_eval.normalize, item["accepted"])):
                raise ValueError("Invalid or repeated question: " + name)
            if not item["support"] or any(not marker or not any(marker in body for body in files[project].values())
                                           for marker in item["support"]):
                raise ValueError("Answer support missing in pinned files: " + name)
            ids.add(name)
            groups[project].append({**item, "mode": "free", "files": dict(sorted(files[project].items()))})
    if len(groups) != 6 or set(groups) != set(files) or any(len(items) != 5 for items in groups.values()):
        raise ValueError("Expected six projects with five questions each")
    return dict(groups), dict(manifests)


def check_entrypoint(task):
    with TemporaryDirectory(prefix="concord-generalization-preflight-") as directory:
        wires = {}
        for arm in ARMS:
            def chat(messages, tools):
                if arm in wires:
                    raise ValueError("Unexpected preflight request")
                wires[arm] = partial.wire_messages(messages)
                answer = partial.action({"action": "answer", "path": None, "text": "offline", "range": None}, 1)
                return pilot.LLMResponse("", [answer], usage=pilot.TokenUsage(0, 0, 0))

            result, (record,) = run_trial(task, arm, Path(directory) / arm, chat)
            if (result.final_answer != "offline" or record["changed_projection"] or record["bindings"] or
                [message["role"] for message in wires[arm]] != ["system", "user"]):
                raise ValueError("Preflight did not start from empty history: " + task["id"])
        if wires[ARMS[0]] != wires[ARMS[1]]:
            raise ValueError("Starting inputs differ: " + task["id"])


def prepare(output):
    reference, _ = pilot.load_frozen(REFERENCE)
    if NATIVE.load(REFERENCE / "audit.json")["status"] != "passed":
        raise ValueError("Previous combined policy run has no passing audit")
    config = pilot.load_config()
    config.require_model()
    if (config.model, config.base_url) != (reference["model"], reference["base_url"]):
        raise ValueError("Model or endpoint differs from the previous combined policy run")
    groups, manifests = load_questions()
    for tasks in groups.values():
        for task in tasks:
            check_entrypoint(task)

    code = dict(reference["source_hashes"])
    code[str(Path(__file__).resolve().relative_to(ROOT))] = NATIVE.sha(__file__)
    output.mkdir(parents=True, exist_ok=False)
    ordered = {project: list(tasks) for project, tasks in sorted(groups.items())}
    rng = Random(20261113)
    for tasks in ordered.values():
        rng.shuffle(tasks)
    NATIVE.save(output / "plan.json", {"projects": {project: [task["id"] for task in tasks]
                                                    for project, tasks in ordered.items()},
        "trials": 60, "questions": 30,
        "reference_run": REFERENCE.name, "reference_protocol_sha256": NATIVE.sha(REFERENCE / "protocol.json"),
        "primary_comparison": "Frozen combined policy versus original Concord, starting with an empty read history.",
        "metrics": ["correctness", "total provider tokens including all calls", "paired task token changes",
                    "projection frequency", "all retrievals and identical repeated retrievals"],
        "execution": "Each frozen question is an independent two-arm run. Errors are recorded at question level.",
        "selection": "Use all authored questions on unseen project snapshots. No filtering by activation or outcome."})
    snapshot_root = output / "code_snapshot"
    for name, expected in code.items():
        source = ROOT / name
        if NATIVE.sha(source) != expected:
            raise ValueError("Experiment code changed: " + name)
        snapshot = snapshot_root / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    for project, tasks in ordered.items():
        folder = output / project
        folder.mkdir()
        NATIVE.save(folder / "sources.json", manifests[project])
        for index, task in enumerate(tasks):
            freeze_question(folder / task["id"], task, index, reference, code, snapshot_root)
    print("Frozen 30 questions across six projects; all 60 starts have empty tool history", flush=True)


def freeze_question(folder, task, index, reference, code, snapshot_root):
    folder.mkdir()
    NATIVE.save(folder / "tasks.json", [task])
    for name in code:
        snapshot = folder / "code_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.hardlink_to(snapshot_root / name)
    trials = [{"project": 0, "arm": arm} for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]
    NATIVE.save(folder / "protocol.json", {**reference, "source_hashes": code, "trials": trials,
        "tasks_sha256": NATIVE.sha(folder / "tasks.json"), "max_requests": len(trials) * ownership_eval.MAX_EVENTS,
        "budget_guard": 320_000, "arms": {"stock": "Original Concord", "section_rank": "Frozen combined policy"},
        "scope": "Read-only public documentation, identical tool contract, no seeded reads or document edits. "
                 "One repetition per arm and question, with a common eight-event limit.",
        "accounting": "Provider usage from the initial request through completion or event limit, including all tools."})


def summarize(pairs):
    arms = {}
    for arm in ARMS:
        rows = [pair["arms"][arm] for pair in pairs]
        arms[arm] = {"correct": sum(row["correct"] for row in rows),
                     "total_tokens": sum(row["tokens"]["total_tokens"] for row in rows),
                     "requests": sum(row["requests"] for row in rows),
                     "retrievals": sum(row["retrievals"] for row in rows),
                     "repeated_retrievals": sum(row["repeated_retrievals"] for row in rows),
                     "projected_tasks": sum(row["projected_requests"] > 0 for row in rows),
                     "bound_tasks": sum(row["bound_requests"] > 0 for row in rows),
                     "section_pair_tasks": sum(row["section_pair_requests"] > 0 for row in rows),
                     "stop_reasons": dict(Counter(row["stop"] for row in rows))}
    changes = [1 - pair["arms"][ARMS[1]]["tokens"]["total_tokens"] /
               pair["arms"][ARMS[0]]["tokens"]["total_tokens"] for pair in pairs]
    return {"questions": len(pairs), "arms": arms,
            "wins_ties_losses": [sum(change > 0 for change in changes), sum(change == 0 for change in changes),
                                 sum(change < 0 for change in changes)],
            "median_token_saving_pct": 100 * median(changes) if changes else None,
            "total_token_saving_pct": 100 * (1 - arms[ARMS[1]]["total_tokens"] / arms[ARMS[0]]["total_tokens"])
            if pairs else None}


def compare(output):
    plan = NATIVE.load(output / "plan.json")
    pairs, incomplete = [], {}
    for project, questions in plan["projects"].items():
        for task_id in questions:
            folder = output / project / task_id
            _, (task,) = pilot.load_frozen(folder)
            if not (folder / "audit.json").is_file():
                failed = folder / "failure.json"
                incomplete[task_id] = NATIVE.load(failed)["error"] if failed.is_file() else "No completed audit"
                continue
            if NATIVE.load(folder / "audit.json")["status"] != "passed":
                raise ValueError("Replay audit did not pass: " + task_id)
            rows = NATIVE.load(folder / "summary.json")["trials"]
            initial = [NATIVE.load(folder / "trials" / f"{task_id}--{arm}" / "call-1/requests.jsonl") for arm in ARMS]
            if initial[0]["payload"] != initial[1]["payload"]:
                raise ValueError("Live first requests differ: " + task_id)
            pairs.append({"id": task_id, "project": project, "category": task["category"],
                          "arms": {row["arm"]: row for row in rows}})
    NATIVE.save(output / "comparison.json", {"planned_questions": plan["questions"], "overall": summarize(pairs),
        "by_project": {project: summarize([pair for pair in pairs if pair["project"] == project])
                       for project in plan["projects"]},
        "by_category": {category: summarize([pair for pair in pairs if pair["category"] == category])
                        for category in CATEGORIES}, "incomplete_questions": incomplete, "pairs": pairs})


def run_suite(output):
    projects = NATIVE.load(output / "plan.json")["projects"]

    def run_project(project):
        for task_id in projects[project]:
            folder = output / project / task_id
            command = [sys.executable, "-B", "-m", __spec__.name]
            for phase in ("live", "audit"):
                process = subprocess.run([*command, phase, str(folder)], cwd=ROOT,
                                         text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if process.returncode:
                    (folder / "execution-error.txt").write_text(process.stdout, encoding="utf-8")
                    print(f"{task_id}: {phase} exited {process.returncode}; {process.stdout.splitlines()[-1]}", flush=True)
                    break
            else:
                rows = NATIVE.load(folder / "summary.json")["trials"]
                stats = ", ".join(f'{row["arm"]} {row["correct"]} {row["tokens"]["total_tokens"]} tokens'
                                  for row in rows)
                print(f"{task_id}: {stats}", flush=True)

    if any((output / project / task_id / "usage.json").exists()
           for project, questions in projects.items() for task_id in questions):
        raise ValueError("Suite already started; existing runs are read-only")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_project, projects))
    compare(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "suite", "live", "audit", "compare"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "suite":
        run_suite(output)
    elif args.command == "compare":
        compare(output)
    else:
        with patch.multiple(pilot, ARMS=ARMS, SCHEMA=partial.SCHEMA, action=partial.action,
                            serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
            pilot.run(output, replay=args.command == "audit")
