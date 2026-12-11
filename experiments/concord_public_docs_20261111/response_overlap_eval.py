"""Evaluate response-local overlap merging against original Concord."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, generalization_eval, overlap_holdout, ownership_eval, partial_sections, projection_replay
from . import response_overlap, section_rank


ROOT, NATIVE = overlap_holdout.ROOT, overlap_holdout.NATIVE
ARMS = ("stock", "response_overlap")
SOURCES = ROOT / "runs/concord-preserve-response-20261113-sources"
BASE_REPLAY = projection_replay.replay


def run_trial(task, arm, root, chat):
    if arm not in ARMS:
        raise ValueError("Unknown trial arm: " + arm)
    projection = section_rank.Projection if arm == "stock" else response_overlap.Projection
    with patch.object(partial_sections, "Projection", projection):
        return ownership_eval.run_trial(task, arm, root, chat)


def replay(task, actions, arm, root, seeded):
    if arm != "response_overlap":
        return BASE_REPLAY(task, actions, arm, root, seeded)
    with patch.object(projection_replay, "ContainedProjection", response_overlap.Projection):
        return BASE_REPLAY(task, actions, "merged", root, seeded)


def prepare(output):
    reference, _ = overlap_holdout.pilot.load_frozen(next(overlap_holdout.REFERENCE.glob("*/*/protocol.json")).parent)
    config = overlap_holdout.pilot.load_config()
    config.require_model()
    if (config.model, config.base_url) != (reference["model"], reference["base_url"]):
        raise ValueError("Model or endpoint differs from the reference")

    projects = load_questions()

    prior = NATIVE.load(overlap_holdout.REFERENCE / "plan.json")["projects"]
    prior_holdout = NATIVE.load(ROOT / "runs/concord-overlap-holdout-20261113-v1/plan.json")["projects"]
    if set(projects) & (set(prior) | set(prior_holdout)):
        raise ValueError("A project already appeared in a previous batch")
    with patch.multiple(generalization_eval, ARMS=ARMS, run_trial=run_trial):
        for tasks, _ in projects.values():
            for task in tasks:
                generalization_eval.check_entrypoint(task)

    code = dict(reference["source_hashes"])
    for module in (overlap_holdout, projection_replay, response_overlap):
        path = Path(module.__file__).resolve()
        code[str(path.relative_to(ROOT))] = NATIVE.sha(path)
    current = Path(__file__).resolve()
    code[str(current.relative_to(ROOT))] = NATIVE.sha(current)

    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / "code_snapshot"
    for name, expected in code.items():
        source = ROOT / name
        if NATIVE.sha(source) != expected:
            raise ValueError("Frozen source changed: " + name)
        destination = snapshots / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    NATIVE.save(output / "plan.json", {"questions": sum(len(tasks) for tasks, _ in projects.values()),
        "projects": {project: [task["id"] for task in tasks] for project, (tasks, _) in projects.items()},
        "rule": "Merge overlapping same-version ranges inside each earlier tool response. Preserve evidence in its "
                "original response and leave the newest result intact.",
        "rule_sha256": code[str(Path(response_overlap.__file__).resolve().relative_to(ROOT))],
        "selection": "Every independently authored question on the pinned new projects; no seeded reads.",
        "error_handling": "Separate provider ledgers; errors in one arm do not cancel the other."})
    with patch.object(generalization_eval, "ARMS", ARMS):
        for project, (tasks, sources) in projects.items():
            folder = output / project
            folder.mkdir()
            NATIVE.save(folder / "sources.json", sources)
            for index, task in enumerate(tasks):
                question = folder / task["id"]
                generalization_eval.freeze_question(question, task, index, reference, code, snapshots)
                protocol = NATIVE.load(question / "protocol.json")
                for trial in protocol["trials"]:
                    arm = trial["arm"]
                    arm_folder = question / arm
                    arm_folder.mkdir()
                    (arm_folder / "tasks.json").hardlink_to(question / "tasks.json")
                    (arm_folder / "code_snapshot").symlink_to("../code_snapshot", target_is_directory=True)
                    NATIVE.save(arm_folder / "protocol.json", {**protocol, "trials": [trial],
                        "max_requests": ownership_eval.MAX_EVENTS, "arms": {arm: "Original Concord" if arm == "stock"
                            else "Response-local overlap merge"}})
    print(f"Frozen {sum(len(tasks) for tasks, _ in projects.values())} questions across {len(projects)} projects", flush=True)


def load_questions():
    projects = {}
    for part in ("part-a", "part-b"):
        directory = SOURCES / part
        manifest = NATIVE.load(directory / "manifest.json")
        sources = manifest["sources"]
        project, = {source["project"] for source in sources}
        if project in projects:
            raise ValueError("Duplicate project: " + project)
        files = {}
        for source in sorted(sources, key=lambda entry: entry["file"]):
            name = source["file"]
            path = directory / project / name
            if (Path(name).name != name or name in files or len(source["commit"]) != 40 or
                source["commit"] not in source["url"] or NATIVE.sha(path) != source["sha256"]):
                raise ValueError("Invalid pinned source: " + name)
            files[name] = path.read_text(encoding="utf-8")
        tasks = []
        for task in manifest["questions"]:
            name = task["id"]
            if (Path(name).name != name or not task["question"].strip() or task["source_project"] != project or
                task["category"] not in generalization_eval.CATEGORIES or not task["support"] or
                not all(marker and any(marker in text for text in files.values()) for marker in task["support"]) or
                benefit_eval.normalize(task["new"]) not in map(benefit_eval.normalize, task["accepted"])):
                raise ValueError("Invalid task or reference evidence: " + name)
            tasks.append({**task, "mode": "free", "files": files})
        if len(tasks) != 5 or len({task["id"] for task in tasks}) != len(tasks):
            raise ValueError("Expected five distinct questions for " + project)
        projects[project] = tasks, sources
    return projects


def replay_archives(output):
    cohorts = defaultdict(list)
    with TemporaryDirectory(prefix="concord-response-archive-") as directory, patch.multiple(
        projection_replay, ARMS=(*projection_replay.ARMS, "response_overlap"), replay=replay
    ):
        for index, (folder, task, name, arm, count, seeded) in enumerate(projection_replay.load_trajectories()):
            if arm == "response_overlap":
                raise ValueError("New projection cannot appear in the archive")
            row = projection_replay.measure(folder, task, name, arm, count, Path(directory) / str(index), seeded)
            cohorts["seeded" if seeded else "free"].append(row)
        totals = {cohort: projection_replay.summarize(rows) for cohort, rows in cohorts.items()}
    with output.open("xb") as stream:
        stream.write(overlap_holdout.pilot.canonical({"overall": totals, "trajectories": cohorts,
                                                     "new_model_requests": 0}) + b"\n")
    print(totals, flush=True)


def compare(output):
    with patch.object(overlap_holdout, "ARMS", ARMS), patch.multiple(
        projection_replay, ARMS=(*projection_replay.ARMS, "response_overlap"), replay=replay
    ):
        overlap_holdout.compare(output)


def run_case(path):
    process = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "trial", str(path)], cwd=ROOT,
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(process.stdout, end="", flush=True)
    process.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "live", "trial", "compare", "replay"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "replay":
        replay_archives(output)
    elif args.command == "trial":
        with patch.object(overlap_holdout, "run_trial", run_trial):
            overlap_holdout.run_pair(output)
    elif args.command == "live":
        plan = NATIVE.load(output / "plan.json")
        folders = [output / project / task for project, tasks in plan["projects"].items() for task in tasks]
        with ThreadPoolExecutor(max_workers=3) as workers:
            list(workers.map(run_case, folders))
        compare(output)
    else:
        compare(output)
