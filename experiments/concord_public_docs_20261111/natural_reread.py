"""Evaluate frozen reread selectors on verified tool histories and prospectively authored follow-ups."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import closing_handoff, closing_transfer, reread_eval as e, reread_ledger
from . import reread_outcomes, reread_results, reread_trace_analysis


QUESTIONS = Path(__file__).with_name("natural_reread_questions.json")
ARCHIVE = e.ROOT / "runs/concord-closing-transfer-20261123"
LIMIT = 1200
OFFLINE_LIMITS = (600, 1200, 2400)
ARMS = ("coverage", "cost", "merged")


def study_run(folder):
    with patch.object(e.base, "run_trial", closing_handoff.run_trial), patch.object(e.reread_cost, "BUDGET", LIMIT):
        reread_results.finish(folder)


def histories(scratch):
    tasks = {}
    for folder in sorted(ARCHIVE.glob("D/handoff/*/stock")):
        _, (task,) = e.pilot.load_frozen(folder)
        project = task["source_project"]
        prior = task["prior"]
        source = e.ROOT / "runs" / prior["archive"]
        names = e.N.load(source / "plan.json")["projects"][project][:2]
        if names != prior["task_ids"] or project in tasks:
            raise ValueError("History selection changed")
        actions, observations = [], []
        for name in names:
            cell = source / project / name
            if (cell / "stock").is_dir():
                cell = cell / "stock"
            steps, seen = closing_transfer.verify_prefix(cell, name, task["files"], scratch / name)
            actions.extend(steps)
            observations.extend(seen)
        if actions != prior["actions"] or observations != prior["stock_observations"]:
            raise ValueError("Inherited observations differ from recorded stock agent history")
        tasks[project] = task
    return tasks


def prepare(out):
    design = e.N.load(e.DESIGN)
    if e.N.sha(e.reread_cost.__file__) != design["selector_sha256"]:
        raise ValueError("Frozen selector changed")
    definitions = e.N.load(QUESTIONS)
    with TemporaryDirectory() as tmp:
        archive = histories(Path(tmp))
    if Counter(q["project"] for q in definitions) != {p: 2 for p in archive}:
        raise ValueError("Expected two new prompts for every transfer project")
    tasks = []
    for q in definitions:
        source = archive[q["project"]]
        text = source["files"][q["main"]]
        # The read prefix consists of the archived native tool actions, with their original paths and ranges.
        tasks.append(dict(id=q["id"], main=q["main"], source_project=q["project"], mode="free",
                          question=q["question"], category=q["category"], new=q["answer"], accepted=[q["answer"]],
                          support=[patterns[0] for patterns in q["facts"]], fact_lines=e.annotations(text, q["facts"]),
                          prior=source["prior"], reads=source["prior"]["actions"], files=source["files"]))
    ref, _ = e.pilot.load_frozen(e.REFERENCE)
    code = dict(ref["source_hashes"])
    for path in [Path(m.__file__) for m in (e, e.reread_cost, closing_handoff, closing_transfer, reread_ledger,
                                            reread_results, reread_trace_analysis, reread_outcomes)] + [Path(__file__), QUESTIONS]:
        code[str(path.resolve().relative_to(e.ROOT))] = e.N.sha(path)
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "code_snapshot"
    for name, digest in code.items():
        path = e.ROOT / name
        if e.N.sha(path) != digest:
            raise ValueError("Code hash mismatch: " + name)
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    max_model, flash_model = design["models"]
    cells = []
    for model, rep, arms in [(max_model, 1, ARMS), (max_model, 2, ARMS[:2]), (flash_model, 1, ARMS[:2])]:
        for task in tasks:
            for arm in arms:
                key = f"{model}/{rep}/handoff/{task['id']}/{arm}"
                folder = out / key
                folder.mkdir(parents=True)
                (folder / "code_snapshot").symlink_to(snapshot, target_is_directory=True)
                e.N.save(folder / "tasks.json", [task])
                e.N.save(folder / "protocol.json", {**ref, "model": model, "source_hashes": code,
                    "tasks_sha256": e.N.sha(folder / "tasks.json"), "max_requests": 8, "budget_guard": 200000,
                    "arms": {arm: arm}, "trials": [{"project": 0, "arm": arm}],
                    "scope": "Inherit the actual tools and observations of two archived independent stock searches. "
                             "Only the follow-up question and not the old questions or answers is sent."})
                cells.append(key)
    Random(241121).shuffle(cells)
    e.N.save(out / "plan.json", {"cells": cells, "models": design["models"], "questions": definitions,
        "live_limit": LIMIT, "offline_limits": OFFLINE_LIMITS, "seed": 241121,
        "primary": "All six transfer projects. Two new questions per project before viewing selector outputs. "
                   "Coverage vs cost, identical 1200-byte older-evidence cap; count returned hidden annotated "
                   "facts, all lookups, exact answers, and total reported tokens. All histories retained.",
        "secondary": "Max same-method repeats for run variability; Flash once; merged-only reference on Max once. "
                     "Separate initially never observed, hidden, and retained annotated facts. "
                     "Run deterministic first-prompt checks at 600, 1200, 2400. No refitting."})


def preflight(out):
    plan = e.N.load(out / "plan.json")
    rows = []
    action = dict(action="answer", text="offline", path=None, range=None)
    with TemporaryDirectory() as tmp, patch.object(e.base, "run_trial", closing_handoff.run_trial):
        for q in plan["questions"]:
            cell = out / plan["models"][0] / "1/handoff" / q["id"]
            _, (task,) = e.pilot.load_frozen(cell / "coverage")
            for limit in OFFLINE_LIMITS:
                wires = {}
                for arm in ARMS:
                    with patch.object(e.reread_cost, "BUDGET", limit), patch.object(
                            e.base.whole_section, "Projection", e.reread_cost.Projection):
                        (wire,), (record,) = e.base.replay_path(task, [action], arm,
                            Path(tmp) / task["id"] / str(limit) / arm)
                    wires[arm] = wire
                    seen = e.expand(record, "observed", task["main"])
                    visible = seen - e.expand(record, "hidden", task["main"])
                    statuses = ["visible" if e.supported(f, visible) else
                                "hidden" if e.supported(f, seen) else "unseen" for f in task["fact_lines"]]
                    charged = record.get("charged_bytes")
                    if charged is not None and charged > limit:
                        raise ValueError("Evidence exceeds byte budget")
                    rows.append(dict(id=q["id"], arm=arm, limit=limit, facts=statuses, active=record["budget_active"],
                                     charged=charged, inherited_actions=len(task["reads"]),
                                     initial_bytes=len(e.pilot.canonical(wire)), digest=e.pilot.digest(e.pilot.canonical(wire).decode())))
                if any(w[-1] != wires["merged"][-1] for w in wires.values()):
                    raise ValueError("Latest tool response differs")
                if any([s == "unseen" for s in r["facts"]] != [s == "unseen" for s in rows[-1]["facts"]]
                       for r in rows[-3:]):
                    raise ValueError("Different observed evidence between arms")
    e.N.save(out / "preflight.json", rows)
    print(f"Checked {len(rows)} initial contexts without model calls")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "preflight", "live", "audit"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    out = args.output.resolve()
    if args.action == "prepare":
        prepare(out)
    elif args.action == "preflight":
        preflight(out)
    elif args.action == "live":
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(study_run, [out / key for key in e.N.load(out / "plan.json")["cells"]]))
    else:
        with patch.object(e.base, "run_trial", closing_handoff.run_trial), patch.object(e.reread_cost, "BUDGET", LIMIT):
            reread_results.compare(out)
            reread_trace_analysis.analyze(out)
            reread_outcomes.analyze(out)
