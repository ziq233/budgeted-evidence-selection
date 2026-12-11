"""One-decision intervention on natural histories, using reference lines only in this diagnostic."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import natural_reread as study, reread_eval as e, structure_analysis


ARMS = ("reference", "control")
MAX_RELATIVE_BYTE_DIFFERENCE = .15


def make_pair(task, messages, record):
    name = task["main"]
    seen = e.expand(record, "observed", name)
    hidden = e.expand(record, "hidden", name)
    visible = seen - hidden
    facts = task["fact_lines"]
    if any(not e.supported(f, seen) for f in facts):
        return "reference not completely observed", None
    missing = [f for f in facts if not e.supported(f, visible)]
    if not missing:
        return "all marked facts already visible", None
    lines = {i: line for i, line in enumerate(task["files"][name].splitlines(keepends=True), 1)}
    def snippet(numbers):
        contents = {(name, n): lines[n] for n in numbers}
        return e.reread_cost.render(contents, contents)
    target = set()
    for fact in missing:
        alternatives = [set(range(lo, hi + 1)) for lo, hi in fact if set(range(lo, hi + 1)) <= seen]
        target.update(min(alternatives, key=lambda z: (len(snippet(z).encode()), min(z))))
    forbidden = {i for fact in facts for lo, hi in fact for i in range(lo, hi + 1)}
    allowed = sorted(hidden - forbidden)
    reference = snippet(target)
    size = len(reference.encode())
    # A contiguous, previously hidden passage in the same document. Match bytes, then distance in source.
    candidates = []
    for first, last in e.reread_cost.intervals(allowed):
        for lo in range(first, last+1):
            for hi in range(lo, min(last, lo+len(target)+4)+1):
                if not lines[lo].strip() or not lines[hi].strip():
                    continue
                span = set(range(lo, hi+1))
                alternate = snippet(span)
                gap = abs(len(alternate.encode()) - size)
                if gap <= MAX_RELATIVE_BYTE_DIFFERENCE * size:
                    candidates.append((gap, abs(lo-min(target)), lo, hi, alternate))
    if not candidates:
        return "no byte-matched same-document control", None
    gap, _, lo, hi, control = min(candidates)
    slots = [i for i, m in enumerate(messages) if m["role"] == "user" and
             m["content"].startswith(structure_analysis.TOOL_RESULT + e.reread_cost.NOTICE)]
    if len(slots) != 1:
        raise ValueError("Expected exactly one prior-evidence slot")
    index, = slots
    paired = {}
    for arm, addition in zip(ARMS, (reference, control), strict=True):
        wire = [dict(m) for m in messages]
        wire[index]["content"] += "\n" + addition
        if wire[-1] != messages[-1]:
            raise ValueError("Changed the latest response")
        paired[arm] = wire
    return "eligible", dict(messages=paired, reference_lines=sorted(target), control_lines=[lo, hi],
                            reference_bytes=size, control_bytes=len(control.encode()), difference=gap)


def prepare(out, parent):
    plan = e.N.load(parent / "plan.json")
    cases, inclusion, keys = {}, {}, []
    protocol = None
    with TemporaryDirectory() as temp, patch.object(e.base, "run_trial", study.closing_handoff.run_trial), patch.object(
            e.base.whole_section, "Projection", e.reread_cost.Projection), patch.object(e.reread_cost, "BUDGET", study.LIMIT):
        for q in plan["questions"]:
            name = q["id"]
            folder = parent / plan["models"][0] / "1/handoff" / name / "coverage"
            protocol, (task,) = e.pilot.load_frozen(folder)
            action = dict(action="answer", text="offline", path=None, range=None)
            (messages,), (rec,) = e.base.replay_path(task, [action], "coverage", Path(temp) / name)
            reason, pair = make_pair(task, messages, rec)
            inclusion[name] = reason
            if pair:
                cases[name] = {**pair, "answer": task["new"]}
                for model in plan["models"]:
                    for rep in (1, 2):
                        for arm in ARMS:
                            keys.append(f"{model}/{rep}/{name}/{arm}")
    Random(241124).shuffle(keys)
    out.mkdir(parents=True, exist_ok=False)
    e.N.save(out / "cases.json", cases)
    e.N.save(out / "plan.json", dict(cells=keys, models=plan["models"], endpoint=protocol["base_url"],
        inclusion=inclusion, parent_plan=e.N.sha(parent / "plan.json"), cases_sha256=e.N.sha(out / "cases.json"),
        study_sha256=e.N.sha(__file__), seed=241124, tolerance=MAX_RELATIVE_BYTE_DIFFERENCE,
        primary="Next action is a correctly formatted exact final answer. Other decision types are tabulated. "
                "Only one call per run; tool actions are intentions, not executed subsequent searches. "
                "Both arms append already seen source lines to the same older observation. All facts must be "
                "observed, some hidden, with a non-annotated same-document byte-matched control. "
                "Oracle diagnostic on selected cases; does not measure deployable selection or completion tokens."))
    print(inclusion, len(keys), "first decisions frozen")


def inputs(out):
    plan = e.N.load(out / "plan.json")
    if e.N.sha(__file__) != plan["study_sha256"] or e.N.sha(out/"cases.json") != plan["cases_sha256"]:
        raise ValueError("Diagnostic code or frozen material changed")
    return plan, e.N.load(out/"cases.json")


def live_cell(job):
    out, key = job
    plan, cases = inputs(out)
    model, _, name, arm = key.split("/")
    cfg = replace(e.pilot.load_config(), model=model)
    folder = out / key
    budget = e.pilot.Budget(folder, 110000, 1)
    e.pilot.schema_request(cfg, {"model": model, "base_url": plan["endpoint"]}, folder/"call-1", budget,
                           cases[name]["messages"][arm], e.partial.SCHEMA, False, lambda: None)


def audit(out):
    plan, cases = inputs(out)
    rows, groups = [], defaultdict(Counter)
    for key in plan["cells"]:
        model, repeat, name, arm = key.split("/")
        folder = out/key
        q = e.N.load(folder/"call-1/requests.jsonl")
        r = e.N.load(folder/"call-1/responses.jsonl")
        ledger = e.N.load(folder/"usage.json")
        payload = q["payload"]
        body = e.N._strict_json(r["raw_response"])
        if (not ledger["accounting_complete"] or ledger["responses"] != 1 or ledger["attempted_requests"] != 1
                or e.pilot.digest(e.pilot.canonical(payload).decode()) != q["payload_sha256"]
                or e.pilot.digest(r["raw_response"]) != r["raw_response_sha256"]
                or payload["messages"] != cases[name]["messages"][arm] or payload["model"] != model
                or payload["enable_thinking"] or payload["temperature"] != 0
                or payload["response_format"]["json_schema"]["schema"] != e.partial.SCHEMA):
            raise ValueError("Provider request did not reconcile: " + key)
        usage = body["usage"]
        if (any(ledger["reported_"+k] != usage[k] for k in ("prompt_tokens","completion_tokens","total_tokens"))
                or ledger["reported_cached_tokens"] != e.pilot.strict_usage(usage)):
            raise ValueError("Provider tokens did not reconcile")
        step = e.pilot.parse(body, e.partial.SCHEMA)
        try:
            native = e.partial.action(step, 1)
            action = native.name
        except ValueError:
            action = "invalid"
        fields = [s.strip().strip("`'\"").strip() for s in (step["text"] or "").split("|")]
        expected = cases[name]["answer"].split("|")
        correct = action == "answer" and len(fields) == len(expected) and all(
            (a.lower() if b in ("yes", "no") else a) == b for a,b in zip(fields, expected))
        rows.append(dict(model=model, repeat=int(repeat), id=name, arm=arm,
                         action=action, correct=correct, tokens=usage["total_tokens"]))
        groups[arm].update(runs=1, correct=correct, tokens=usage["total_tokens"])
        groups[arm][action] += 1
    e.N.save(out/"comparison.json", dict(rows=rows, groups=groups))
    print(dict(groups))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "live", "audit"))
    cli.add_argument("out", type=Path)
    cli.add_argument("--parent", type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    if args.action == "prepare":
        prepare(out, args.parent)
    elif args.action == "live":
        plan, _ = inputs(out)
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(live_cell, [(out, k) for k in plan["cells"]]))
    else:
        audit(out)
