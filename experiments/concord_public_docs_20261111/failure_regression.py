"""Regression-test the frozen overlap merge on previously unsuccessful public-document tasks."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, generalization_eval, list_unit_eval, list_unit_seeded_eval, overlap_holdout
from . import ownership_eval, partial, partial_sections, pilot, projection_replay


ROOT, NATIVE = overlap_holdout.ROOT, pilot.native
RUNS = ROOT / "runs"
INVENTORY = RUNS / "concord-preserve-response-20261113-v1/failure-inventory.json"
REFERENCE = RUNS / "concord-overlap-holdout-20261113-v1"
ARMS = overlap_holdout.ARMS
BASE_RUN = pilot.run_trial
BASE_SCORE = pilot.score
BASE_ACTION, BASE_WIRE, BASE_SCHEMA = pilot.action, pilot.serialized_messages, pilot.SCHEMA


def cases():
    inventory = NATIVE.load(INVENTORY)
    tasks, sources = {}, {}
    for batch in inventory["older_batches"]:
        if not batch["failures"]:
            continue
        folder = RUNS / batch["run"]
        _, frozen = pilot.load_frozen(folder)
        by_id = {task["id"]: task for task in frozen}
        for failure in batch["failures"]:
            task = by_id[failure["id"]]
            mode = ("revision_legacy" if batch["run"].endswith(("cross-v1", "sections-full-v1", "docs-20261111-v2"))
                    else "revision_range") if "after" in task else (
                        "one_seed" if "probe" in task else "seeded" if batch["run"].startswith("concord-benefit-")
                        else "free")
            # Archive aliases may share the question, sources and collection protocol.
            key = pilot.digest(pilot.canonical([task["question"], task["files"], task.get("after"),
                                               task.get("reads"), mode]).decode())
            tasks[key] = task, mode
            sources.setdefault(key, set()).add(str(folder.relative_to(ROOT)))
    recent = RUNS / "concord-generalization-20261113-v1"
    projects = NATIVE.load(recent / "plan.json")["projects"]
    failed = {row["id"] for row in inventory["recent_non_success_pairs"]}
    for project, questions in projects.items():
        for question in failed & set(questions):
            folder = recent / project / question
            _, (task,) = pilot.load_frozen(folder)
            key = pilot.digest(pilot.canonical(task).decode())
            tasks[key] = task, "free"
            sources[key] = {str(folder.relative_to(ROOT))}
    return [(task, mode, sorted(sources[key])) for key, (task, mode) in sorted(tasks.items())]


def immutable_trial(task, arm, root, chat):
    projection = pilot.Projection if arm == "stock" else projection_replay.ContainedProjection
    with patch.object(partial_sections, "Projection", projection):
        return ownership_eval.run_trial(task, arm, root, chat)


def contract(mode):
    if mode == "revision_legacy":
        return BASE_ACTION, BASE_WIRE, BASE_SCHEMA
    return partial.action, partial.wire_messages, partial.SCHEMA


def run_trial(task, arm, root, chat):
    mode = task["regression_mode"]
    projection = pilot.Projection if arm == "stock" else projection_replay.ContainedProjection
    if mode == "seeded":
        with patch.object(benefit_eval.simplified, "Projection", projection):
            return benefit_eval.run_trial(task, arm, root, chat)
    if mode == "one_seed":
        with patch.object(list_unit_seeded_eval.list_unit_eval, "run_trial", immutable_trial):
            return list_unit_seeded_eval.run_trial(task, arm, root, chat)
    if mode.startswith("revision_"):
        if mode == "revision_legacy":
            workspace, system = pilot.Workspace, pilot.SYSTEM
        else:
            workspace, system = partial.Workspace, partial.SYSTEM
        with patch.multiple(pilot, Projection=projection, Workspace=workspace, SYSTEM=system):
            return BASE_RUN(task, arm, root, chat)
    return immutable_trial(task, arm, root, chat)


def score(task, arm, result, records, usage):
    mode = task["regression_mode"]
    baseline = BASE_SCORE if mode.startswith("revision_") else generalization_eval.score
    row = baseline(task, arm, result, records, usage)
    if mode == "one_seed":
        row["correct"] = row["answer"].strip("`\"'").strip() in task["accepted"]
    if task["id"].endswith("--free"):
        row["correct"] = row["answer"].strip("`\"'").strip() in task["accepted"]
    row["removed_excerpts"] = sum(record.get("removed_excerpts", 0) for record in records)
    return row


def preflight(task):
    action, encode, _ = contract(task["regression_mode"])
    requests = {}
    with TemporaryDirectory(prefix="concord-failure-regression-") as directory:
        for arm in ARMS:
            requests[arm] = []

            def chat(messages, tools):
                requests[arm].append(encode(messages))
                value = {"action": "answer", "path": None, "text": "offline probe", "range": None}
                if task["regression_mode"] == "revision_legacy":
                    value.pop("range")
                    value.update(start_line=None, end_line=None)
                return pilot.LLMResponse("", [action(value, len(requests[arm]))], usage=pilot.TokenUsage(0, 0, 0))

            result, records = run_trial(task, arm, Path(directory) / arm, chat)
            if result.final_answer != "offline probe" or len(records) != len(requests[arm]):
                raise ValueError("Regression preflight did not complete: " + task["id"])
        if requests["stock"][0] != requests["merged"][0] and task["regression_mode"] not in ("seeded", "one_seed"):
            raise ValueError("Unseeded first provider inputs differ: " + task["id"])


def prepare(output):
    plan = NATIVE.load(REFERENCE / "plan.json")
    project, questions = next(iter(plan["projects"].items()))
    reference, _ = pilot.load_frozen(REFERENCE / project / questions[0] / "merged")
    config = pilot.load_config()
    config.require_model()
    if (config.model, config.base_url) != (reference["model"], reference["base_url"]):
        raise ValueError("Model or endpoint differs from the overlap holdout")
    code = dict(reference["source_hashes"])
    for path in (Path(__file__), Path(list_unit_eval.__file__), Path(list_unit_seeded_eval.__file__)):
        code[str(path.resolve().relative_to(ROOT))] = NATIVE.sha(path)
    selected = cases()
    if not selected:
        raise ValueError("No historical failures found")
    output.mkdir(parents=True, exist_ok=False)
    for name, digest in code.items():
        source = ROOT / name
        if NATIVE.sha(source) != digest:
            raise ValueError("Frozen source changed: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source.read_bytes())
    runs = {}
    for index, (original, mode, sources) in enumerate(selected):
        task = {**original, "regression_mode": mode}
        preflight(task)
        key = f"{index + 1:02d}-{task['id']}"
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        runs[key] = {"id": task["id"], "mode": mode, "archives": sources, "arm_order": order}
        for arm in order:
            folder = output / key / arm
            folder.mkdir(parents=True)
            (folder / "code_snapshot").symlink_to("../../code_snapshot", target_is_directory=True)
            NATIVE.save(folder / "tasks.json", [task])
            NATIVE.save(folder / "protocol.json", {**reference, "source_hashes": code,
                "tasks_sha256": NATIVE.sha(folder / "tasks.json"), "trials": [{"project": 0, "arm": arm}],
                "arms": {arm: "Historical failure regression"}, "max_requests": 16,
                "scope": "Prior failure cases, original question and source snapshots, equal historical read setup. "
                         "Independent ledgers; one repetition per arm; no retries or response repairs."})
    NATIVE.save(output / "plan.json", {"cases": runs, "questions": len({task["question"] for task, _, _ in selected}),
        "inventory_sha256": NATIVE.sha(INVENTORY), "selector_sha256": NATIVE.sha(projection_replay.__file__)})
    print(f"Frozen {len(runs)} conditions over {len({task['question'] for task, _, _ in selected})} old questions", flush=True)


def run_case(folder):
    order = NATIVE.load(folder.parent / "plan.json")["cases"][folder.name]["arm_order"]
    for arm in order:
        target = folder / arm
        if (target / "usage.json").exists():
            raise ValueError("Trial already started: " + str(target))
        _, (task,) = pilot.load_frozen(target)
        action, encode, schema = contract(task["regression_mode"])
        with patch.multiple(pilot, ARMS=(arm,), SCHEMA=schema, action=action, serialized_messages=encode,
                            run_trial=run_trial, score=score):
            try:
                pilot.run(target)
            except RuntimeError:
                if not (target / "failure.json").exists():
                    raise
                print(f"{folder.name} {arm}: {NATIVE.load(target / 'failure.json')['error']}", flush=True)
                continue
            pilot.run(target, replay=True)


def compare(output):
    plan = NATIVE.load(output / "plan.json")
    pairs, totals = {}, {arm: Counter() for arm in ARMS}
    both_correct = {arm: 0 for arm in ARMS}
    for key, case in plan["cases"].items():
        rows = {}
        inputs = {}
        for arm in ARMS:
            path = output / key / arm
            ledger = NATIVE.load(path / "usage.json")
            totals[arm].update(total_tokens=ledger["reported_total_tokens"], responses=ledger["responses"],
                               missing_responses=ledger["attempted_requests"] - ledger["responses"])
            request = path / "trials" / f"{case['id']}--{arm}" / "call-1/requests.jsonl"
            if request.is_file():
                inputs[arm] = NATIVE.load(request)["payload"]
            if not (path / "audit.json").exists():
                rows[arm] = {"correct": False, "error": NATIVE.load(path / "failure.json")["error"],
                             "total_tokens": ledger["reported_total_tokens"]}
                totals[arm].update(errors=1)
            else:
                row, = NATIVE.load(path / "summary.json")["trials"]
                rows[arm] = row
                totals[arm].update(correct=row["correct"], completed=1,
                                   projected_trials=row["projected_requests"] > 0)
        if (set(inputs) == set(ARMS) and case["mode"] not in ("seeded", "one_seed") and
            inputs["stock"] != inputs["merged"]):
            raise ValueError("Unseeded first live inputs differ: " + key)
        if all(row["correct"] for row in rows.values()):
            for arm in ARMS:
                both_correct[arm] += rows[arm]["tokens"]["total_tokens"]
        pairs[key] = {**case, "arms": rows}
    NATIVE.save(output / "comparison.json", {"conditions": len(pairs), "questions": plan["questions"],
        "arms": totals, "both_correct_tokens": both_correct, "pairs": pairs})
    print(totals, flush=True)


def live(output):
    def run(key):
        process = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "trial", str(output / key)],
                                 cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(process.stdout, end="", flush=True)
        process.check_returncode()

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, NATIVE.load(output / "plan.json")["cases"]))
    compare(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "live", "trial", "compare"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "live": live, "trial": run_case, "compare": compare}[args.command](args.output.resolve())
