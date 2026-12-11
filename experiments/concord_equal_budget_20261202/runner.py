"""Paired 1,200-byte BM25 projections on fixed document snapshots and identical reads."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.concord_public_docs_20261111 import partial, reread_cost as selector
from experiments.concord_public_docs_20261111 import reread_eval as evaluation

pilot = evaluation.pilot
native = pilot.native
ROOT = evaluation.ROOT
ARMS = ("whole_bm25", "facet_rr")
LIMIT = 1200
REFERENCE = ROOT / "runs/concord-natural-reread-20261124/qwen3.8-max/1/handoff/astro-redirect-output/coverage"
original_facets = selector.facets


def whole_question(question):
    """Exactly the cleaned tokens seen by the per-facet scorer, in one query."""
    return [" ".join(original_facets(question))]


class Projection(selector.Projection):
    def __init__(self, arm, task, revision, workspace):
        if arm not in ARMS:
            raise ValueError("Unknown selector: " + arm)
        super().__init__("coverage", task, revision, workspace)
        self.paired_arm = arm

    def __call__(self, messages, **kwargs):
        split = whole_question if self.paired_arm == "whole_bm25" else original_facets
        with patch.object(selector, "facets", split):
            sent = super().__call__(messages, **kwargs)
        record = self.records[-1]
        # Identical to the historical scorer except for the number of sorted queues.
        record["older_budget_limit"] = LIMIT
        record["older_charged_bytes"] = record.get("older_output_bytes", 0)
        if record["older_charged_bytes"] > LIMIT:
            raise ValueError("Older evidence exceeds its byte budget")
        for field in ("observed", "hidden", "last_observation"):
            record[field] = {source: [list(span) for span in spans] for source, spans in record[field].items()}
        return sent


@contextmanager
def use_projection():
    with patch.object(selector, "BUDGET", LIMIT), patch.object(evaluation.base.whole_section, "Projection", Projection):
        yield


def field_values(text):
    return [value.strip().strip("`'\"").strip() for value in text.split("|")]


def score(task, arm, result, records, usage):
    row = evaluation.score(task, arm, result, records, usage)
    answers = field_values(result.final_answer)
    matches = [i < len(answers) and answers[i] in {f["answer"], *f["aliases"]} for i, f in enumerate(task["facts"])]
    row.update(correct=(len(answers) == len(matches) and all(matches) and result.stop_reason == "answer"),
               field_correct=matches, first_support=support(task, records[0]), answer=result.final_answer,
               older_charged_bytes=[r["older_charged_bytes"] for r in records])
    return row


def support(task, record):
    seen = evaluation.expand(record, "observed", task["main"])
    visible = seen - evaluation.expand(record, "hidden", task["main"])
    return ["visible" if evaluation.supported(fact, visible) else
            "hidden" if evaluation.supported(fact, seen) else "unseen" for fact in task["fact_lines"]]


def read_task(q):
    identifier = q["id"]
    if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", identifier):
        raise ValueError(f"Invalid task ID: {identifier!r}")
    relative = Path(q["source"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Source must be a local project-relative path: " + identifier)
    source = (ROOT / relative).resolve(strict=True)
    if not source.is_relative_to(ROOT):
        raise ValueError("Source leaves project: " + identifier)
    # Concord reads text in universal-newline mode. Preserve the original byte hash
    # separately and compare the reconstructed reads against that same text view.
    content = source.read_text(encoding="utf-8")
    lines = content.splitlines()
    if len(lines) < 24:
        raise ValueError("Source does not support the prescribed 24-line read: " + identifier)
    question, facts = q["question"], q["facts"]
    if len(original_facets(question)) != 2 or len(facts) != 2:
        raise ValueError("Expected two question facets and two annotated fields: " + identifier)
    for fact in facts:
        answers = [fact["answer"], *fact["aliases"]]
        if not all(isinstance(a, str) and a.strip() and "|" not in a for a in answers):
            raise ValueError("Invalid answer field: " + identifier)
        if not fact["spans"] or any(not isinstance(span, list) or len(span) != 2 or
                                     any(type(n) is not int for n in span) or not 1 <= span[0] <= span[1] <= len(lines)
                                     for span in fact["spans"]):
            raise ValueError("Invalid annotation interval: " + identifier)
    if any(end <= 8 for start, end in facts[1]["spans"]):
        raise ValueError("Latest eight lines can independently support the second field: " + identifier)
    name = source.name
    gold = "|".join(f["answer"] for f in facts)
    return dict(id=identifier, main=name, source=relative.as_posix(), source_sha256=native.sha(source),
                source_project=q["project"], category=q.get("category", "two_facet"), mode="free", files={name: content},
                reads=[[name, None, None], [name, 1, 24], [name, 1, 8]], question=question, facts=facts,
                new=gold, accepted=[gold], support=[lines[f["spans"][0][0]-1] for f in facts],
                fact_lines=[f["spans"] for f in facts])


def prepare(out, questions, repeats):
    if repeats < 1:
        raise ValueError("Repeats must be positive")
    raw = questions.read_bytes()
    definitions = json.loads(raw)
    if not isinstance(definitions, list) or not definitions:
        raise ValueError("Expected a nonempty JSON array of questions")
    tasks = [read_task(q) for q in definitions]
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task ID")
    ref = native.load(REFERENCE / "protocol.json")
    official = native.verify_official()
    if {k: v for k, v in official.items() if k != "existing_cache_extras"} != {
        k: v for k, v in ref["official"].items() if k != "existing_cache_extras"
    }:
        raise ValueError("Upstream source differs from the reference implementation")
    ref["official"] = official
    hashes = {**ref["source_hashes"], str(Path(__file__).resolve().relative_to(ROOT)): native.sha(Path(__file__))}
    out.mkdir(parents=True, exist_ok=False)
    (out / "questions.json").write_bytes(raw)
    for name, expected in hashes.items():
        path = ROOT / name
        if native.sha(path) != expected:
            raise ValueError("Changed source: " + name)
        destination = out / "code_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    model = ref["model"]
    cells = []
    for rep in range(1, repeats + 1):
        for t in tasks:
            for arm in ARMS:
                key = f"{model}/{rep}/continued/{t['id']}/{arm}"
                folder = out / key
                folder.mkdir(parents=True)
                (folder / "code_snapshot").symlink_to(out / "code_snapshot", target_is_directory=True)
                native.save(folder / "tasks.json", [t])
                native.save(folder / "protocol.json", {**ref, "arms": {arm: arm}, "trials": [{"project": 0, "arm": arm}],
                            "tasks_sha256": native.sha(folder/"tasks.json"), "source_hashes": hashes,
                            "scope": "Full document, first 24, then first 8 lines. Measure the following eight model decisions."})
                cells.append(key)
    seed = 20261202
    Random(seed).shuffle(cells)
    native.save(out / "plan.json", dict(cells=cells, questions=definitions, models=[model], repeats=repeats,
                questions_sha256=native.sha(out/"questions.json"), budget=LIMIT, order_seed=seed,
                history="Prescribed full, lines 1–24, lines 1–8; all three actual tool results verified against source.",
                arms=list(ARMS), source_hashes={t["source"]: t["source_sha256"] for t in tasks}))
    print(f"Prepared {len(tasks)} questions and {len(cells)} cells, model={model}.", flush=True)


def load_plan(out):
    plan = native.load(out / "plan.json")
    if native.sha(out/"questions.json") != plan["questions_sha256"] or native.load(out/"questions.json") != plan["questions"]:
        raise ValueError("Frozen question bank changed")
    return plan


def preflight(out):
    plan = load_plan(out)
    dummy = dict(action="answer", text="offline", path=None, range=None)
    rows = []
    with TemporaryDirectory() as temp, use_projection():
        for q in plan["questions"]:
            first_pair = []
            latest_outputs = []
            for arm in ARMS:
                folder = out / plan["models"][0] / "1/continued" / q["id"] / arm
                _, (task,) = pilot.load_frozen(folder)
                (wire,), (r,) = evaluation.base.replay_path(task, [dummy], arm, Path(temp)/q["id"]/arm)
                seen = evaluation.expand(r, "observed", task["main"])
                expected = set(range(1, len(task["files"][task["main"]].splitlines()) + 1))
                latest = evaluation.expand(r, "last_observation", task["main"])
                statuses = support(task, r)
                if seen != expected or latest != set(range(1, 9)) or "unseen" in statuses:
                    raise ValueError("Incomplete full or latest read: " + q["id"])
                row = dict(id=task["id"], project=task["source_project"], arm=arm, limit=LIMIT, facts=statuses,
                           charged=r["older_charged_bytes"], active=r["budget_active"], native_hash=r["native_hash"],
                           initial_bytes=len(pilot.canonical(wire)), digest=pilot.digest(pilot.canonical(wire).decode()),
                           seen_line_count=len(seen), facets=original_facets(task["question"]))
                rows.append(row)
                first_pair.append(row)
                latest_outputs.append(wire[-1])
            if first_pair[0]["native_hash"] != first_pair[1]["native_hash"] or latest_outputs[0] != latest_outputs[1]:
                raise ValueError("Mismatched native history or latest tool result: " + q["id"])
    native.save(out/"preflight.json", rows)
    print(f"Verified {len(rows)} initial inputs offline.", flush=True)


def run_one(folder):
    with (folder/".cell.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol, _ = pilot.load_frozen(folder)
        if (folder/"failure.json").exists():
            raise RuntimeError(f"Previous failed cell, no new provider call: {folder}")
        arm, = protocol["arms"]
        config = pilot.load_config()
        if config.model != protocol["model"] or config.base_url != protocol["base_url"]:
            raise ValueError("Configured model/endpoint differs from frozen protocol")
        with use_projection(), patch.multiple(pilot, ARMS=(arm,), SCHEMA=partial.SCHEMA, action=partial.action,
                serialized_messages=partial.wire_messages, run_trial=evaluation.base.run_trial, score=score):
            if not (folder/"usage.json").exists():
                pilot.run(folder)
            if not (folder/"summary.json").exists():
                raise RuntimeError(f"Incomplete cell with existing ledger. Refusing to resubmit: {folder}")
            if not (folder/"audit.json").exists():
                pilot.run(folder, replay=True)
            audit = native.load(folder/"audit.json")
            if audit["status"] != "passed" or not native.load(folder/"usage.json")["accounting_complete"]:
                raise ValueError("Cell does not reconcile: " + str(folder))


def live(out, args):
    plan = load_plan(out)
    if not (out/"preflight.json").is_file():
        raise ValueError("Run the offline preflight before live")
    cells = []
    for key in plan["cells"]:
        _, rep, _, task, arm = key.split("/")
        if ((not args.task or task in args.task) and (args.repeat is None or int(rep) == args.repeat)
                and (not args.arm or arm == args.arm)):
            cells.append(out/key)
    if not cells or args.workers < 1:
        raise ValueError("Empty cell selection or invalid worker count")
    if args.workers == 1:
        for cell in cells:
            run_one(cell)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_one, cells))


def compare(out):
    plan = load_plan(out)
    rows = []
    for key in plan["cells"]:
        folder = out/key
        model, rep, _, task, arm = key.split("/")
        if not (folder/"audit.json").exists():
            raise ValueError("Missing audited cell: " + key)
        row, = native.load(folder/"summary.json")["trials"]
        usage, audit = native.load(folder/"usage.json"), native.load(folder/"audit.json")
        if (not usage["accounting_complete"] or audit["status"] != "passed" or
                audit["usage"]["total_tokens"] != row["tokens"]["total_tokens"] or
                usage["reported_total_tokens"] != row["tokens"]["total_tokens"]):
            raise ValueError("Unreconciled usage: " + key)
        rows.append(dict(row, id=task, model=model, repeat=int(rep)))
    native.save(out/"comparison.json", {"rows": rows})
    print(f"Verified {len(rows)} completed cells.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("out", type=Path)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2)
    for action in ("preflight", "compare"):
        commands.add_parser(action).add_argument("out", type=Path)
    p = commands.add_parser("live")
    p.add_argument("out", type=Path)
    p.add_argument("--task", action="append", help="Repeat to select multiple task IDs")
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--repeat", type=int)
    p.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    out = args.out.resolve()
    if args.command == "prepare":
        prepare(out, args.questions, args.repeats)
    elif args.command == "preflight":
        preflight(out)
    elif args.command == "live":
        live(out, args)
    else:
        compare(out)


if __name__ == "__main__":
    main()
