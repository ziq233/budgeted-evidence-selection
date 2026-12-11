"""Evaluate the frozen overlap rule on new public documentation projects."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, generalization_eval as baseline, ownership_eval, partial, partial_sections, pilot
from . import projection_replay, section_rank


ARMS = ("stock", "merged")
ROOT, NATIVE = baseline.ROOT, baseline.NATIVE
SOURCES = ROOT / "runs/concord-overlap-holdout-20261113-sources"
REFERENCE = ROOT / "runs/concord-generalization-20261113-v1"


def run_trial(task, arm, root, chat):
    projection = section_rank.Projection if arm == "stock" else projection_replay.ContainedProjection
    with patch.object(partial_sections, "Projection", projection):
        return ownership_eval.run_trial(task, arm, root, chat)


def score(task, arm, result, records, usage):
    row = baseline.score(task, arm, result, records, usage)
    row["removed_excerpts"] = sum(record.get("removed_excerpts", 0) for record in records)
    return row


def load_questions():
    projects = {}
    for part in ("part-a", "part-b"):
        directory = SOURCES / part
        manifest = NATIVE.load(directory / "manifest.json")
        documents, sources, tasks = defaultdict(dict), defaultdict(list), defaultdict(list)
        for entry in manifest["sources"]:
            project, name = entry["project"], entry["file"]
            if Path(project).name != project or Path(name).name != name or name in documents[project]:
                raise ValueError("Invalid or repeated document: " + name)
            path = directory / project / name
            if NATIVE.sha(path) != entry["sha256"] or len(entry["commit"]) != 40 or entry["commit"] not in entry["url"]:
                raise ValueError("Invalid or changed pinned document: " + str(path))
            documents[project][name] = path.read_text(encoding="utf-8")
            sources[project].append(entry)
        for item in manifest["questions"]:
            project, task_id = item["source_project"], item["id"]
            if Path(task_id).name != task_id or item["category"] not in baseline.CATEGORIES or not item["question"].strip():
                raise ValueError("Invalid question: " + task_id)
            files = dict(sorted(documents[project].items()))
            if (benefit_eval.normalize(item["new"]) not in map(benefit_eval.normalize, item["accepted"]) or
                not item["support"] or any(not marker or not any(marker in body for body in files.values())
                                           for marker in item["support"])):
                raise ValueError("Question evidence or scoring is incomplete: " + task_id)
            tasks[project].append({**item, "files": files, "mode": "free"})
        if set(projects) & set(documents) or set(tasks) != set(documents):
            raise ValueError("Projects must have distinct document and question sets")
        projects.update({project: (tasks[project], sources[project]) for project in sorted(tasks)})
    ids = [task["id"] for tasks, _ in projects.values() for task in tasks]
    if len(projects) != 4 or len(ids) != len(set(ids)) or any(len(tasks) != 5 for tasks, _ in projects.values()):
        raise ValueError("Expected 20 unique questions from four projects")
    return projects


def prepare(output):
    plan = NATIVE.load(REFERENCE / "plan.json")
    project, questions = next(iter(plan["projects"].items()))
    reference, _ = pilot.load_frozen(REFERENCE / project / questions[0])
    config = pilot.load_config()
    config.require_model()
    if (config.model, config.base_url) != (reference["model"], reference["base_url"]):
        raise ValueError("Model or endpoint differs from the reference")
    projects = load_questions()
    if set(projects) & set(plan["projects"]):
        raise ValueError("Holdout reuses a previous project")
    with patch.multiple(baseline, ARMS=ARMS, run_trial=run_trial):
        for tasks, _ in projects.values():
            for task in tasks:
                baseline.check_entrypoint(task)
    code = dict(reference["source_hashes"])
    for path in (Path(__file__), Path(projection_replay.__file__)):
        code[str(path.resolve().relative_to(ROOT))] = NATIVE.sha(path)
    output.mkdir(parents=True, exist_ok=False)
    snapshot_root = output / "code_snapshot"
    for name, checksum in code.items():
        data = (ROOT / name).read_bytes()
        if pilot.sha256(data).hexdigest() != checksum:
            raise ValueError("Frozen code changed: " + name)
        path = snapshot_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    rng = Random(20261113)
    for tasks, _ in projects.values():
        rng.shuffle(tasks)
    NATIVE.save(output / "plan.json", {"questions": 20, "trials": 40,
        "projects": {project: [task["id"] for task in tasks] for project, (tasks, _) in projects.items()},
        "rule": "Combine overlapping older ranges with the same source ID and version, preserving every contiguous "
                "observed passage and the latest result. Emit only smaller prompts.",
        "selection": "All independently authored tasks, no seeded reads and no outcome-based selection.",
        "error_handling": "Each arm has a separate ledger. A failed arm does not cancel the other arm.",
        "comparisons": ["Full freely chosen retrieval paths", "Offline projection on identical recorded paths"],
        "rule_sha256": code[str(Path(projection_replay.__file__).resolve().relative_to(ROOT))]})
    with patch.object(baseline, "ARMS", ARMS):
        for project, (tasks, sources) in projects.items():
            folder = output / project
            folder.mkdir()
            NATIVE.save(folder / "sources.json", sources)
            for index, task in enumerate(tasks):
                baseline.freeze_question(folder / task["id"], task, index, reference, code, snapshot_root)
                path = folder / task["id"] / "protocol.json"
                protocol = NATIVE.load(path)
                question_folder = path.parent
                for trial in protocol["trials"]:
                    arm = trial["arm"]
                    arm_folder = question_folder / arm
                    arm_folder.mkdir()
                    (arm_folder / "tasks.json").hardlink_to(question_folder / "tasks.json")
                    (arm_folder / "code_snapshot").symlink_to("../code_snapshot", target_is_directory=True)
                    NATIVE.save(arm_folder / "protocol.json", {**protocol, "trials": [trial],
                        "max_requests": ownership_eval.MAX_EVENTS, "arms": {arm: "Original Concord" if arm == "stock"
                            else "Frozen same-version overlap merge"}})
    print("Frozen 20 questions in four unseen projects; 40 identical empty-history starts", flush=True)


def run_case(folder):
    process = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "trial", str(folder)],
                             cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(process.stdout, end="", flush=True)
    process.check_returncode()


def run_pair(folder):
    order = [trial["arm"] for trial in NATIVE.load(folder / "protocol.json")["trials"]]
    for arm in order:
        arm_folder = folder / arm
        if (arm_folder / "usage.json").exists():
            raise ValueError("Existing runs are read-only: " + folder.name)
        with patch.multiple(pilot, ARMS=(arm,), SCHEMA=partial.SCHEMA, action=partial.action,
                            serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
            try:
                pilot.run(arm_folder)
            except RuntimeError:
                if not (arm_folder / "failure.json").is_file():
                    raise
                print(f"{folder.name} {arm}: {NATIVE.load(arm_folder / 'failure.json')['error']}", flush=True)
                continue
            pilot.run(arm_folder, replay=True)


def compare(output):
    plan = NATIVE.load(output / "plan.json")
    pairs, errors, paths = [], {}, []
    reported = {arm: Counter() for arm in ARMS}
    with TemporaryDirectory(prefix="concord-overlap-holdout-replay-") as directory:
        for project, questions in plan["projects"].items():
            for task_id in questions:
                folder = output / project / task_id
                _, (task,) = pilot.load_frozen(folder)
                rows, calls = {}, []
                for arm in ARMS:
                    arm_folder = folder / arm
                    stats = NATIVE.load(arm_folder / "usage.json")
                    reported[arm].update(responses=stats["responses"], total_tokens=stats["reported_total_tokens"],
                                         cached_tokens=stats["reported_cached_tokens"],
                                         missing_responses=stats["attempted_requests"] - stats["responses"])
                    request = arm_folder / "trials" / f"{task_id}--{arm}" / "call-1/requests.jsonl"
                    if request.is_file():
                        calls.append(NATIVE.load(request)["payload"])
                    if not (arm_folder / "audit.json").is_file():
                        failure = NATIVE.load(arm_folder / "failure.json")
                        errors.setdefault(task_id, {})[arm] = failure["error"]
                        continue
                    row, = NATIVE.load(arm_folder / "summary.json")["trials"]
                    rows[arm] = row
                    reported[arm].update(correct=row["correct"], completed=1)
                    paths.append(projection_replay.measure(arm_folder, task, output.name, arm, row["requests"],
                                                           Path(directory) / f"{task_id}--{arm}", False))
                if len(calls) == 2 and calls[0] != calls[1]:
                    raise ValueError("Different first input: " + task_id)
                if len(rows) == len(ARMS):
                    pairs.append({"id": task_id, "project": project, "category": task["category"], "arms": rows})
    with patch.object(baseline, "ARMS", ARMS):
        overall = baseline.summarize(pairs)
        by_project = {project: baseline.summarize([pair for pair in pairs if pair["project"] == project])
                      for project in plan["projects"]}
        both_correct = baseline.summarize([pair for pair in pairs if all(row["correct"] for row in pair["arms"].values())])
    fixed = {arm: projection_replay.summarize([path for path in paths if path["archive_arm"] == arm]) for arm in ARMS}
    NATIVE.save(output / "comparison.json", {"planned_questions": plan["questions"], "overall": overall,
        "by_project": by_project, "both_correct": both_correct, "incomplete": errors, "pairs": pairs,
        "recorded_live_usage": reported, "fixed_history": fixed, "fixed_history_paths": paths})
    print(overall, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "live", "trial", "compare"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "live":
        projects = NATIVE.load(output / "plan.json")["projects"]
        folders = [output / project / name for project, tasks in projects.items() for name in tasks]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_case, folders))
        compare(output)
    elif args.command == "trial":
        run_pair(output)
    else:
        compare(output)
