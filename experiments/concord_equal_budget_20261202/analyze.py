"""Audit saved provider receipts and calculate paired, offline statistics for the equal-budget trial."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from math import comb
from pathlib import Path
from tempfile import NamedTemporaryFile

ARMS = ("whole_bm25", "facet_rr")
ROOT = Path(__file__).resolve().parents[2]
BUDGET = 1200
TOOL_PREFIX = "Workspace tool result:\n"
NOTICE = "[Selected earlier evidence; omitted lines remain available through the tools.]\n"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")
METRICS = (
    "runs", "second_initial_visible", "both_initial_visible", "correct", "first_correct", "second_correct", "lookups", "annotated_recoveries",
    "second_recoveries", "cells_with_annotated_recovery", "cells_with_second_recovery",
    "terminal_lookup_unobserved", "requests", *TOKEN_FIELDS,
)


def read(path):
    return json.loads(path.read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        check(key not in result, f"Duplicate row {key}")
        result[key] = row
    return result


def lines(record, field, filename):
    return {n for lo, hi in record[field].get(filename, []) for n in range(lo, hi + 1)}


def covered(spans, visible):
    return any(span <= visible for span in spans)


def annotate_recovery(previous, following, filename, facts):
    seen = lines(previous, "observed", filename)
    hidden = lines(previous, "hidden", filename)
    received = lines(following, "last_observation", filename)
    visible = seen - hidden
    return [i + 1 for i, spans in enumerate(facts) if covered(spans, seen) and not covered(spans, visible)
            and any(span <= received and span & hidden for span in spans)]


def receipt(trial, step, model):
    call = trial / f"call-{step}"
    req = read(call / "requests.jsonl")
    res = read(call / "responses.jsonl")
    check(req["request_number"] == res["request_number"] == step, f"Receipt number mismatch at {call}")
    payload = req["payload"]
    encoded, raw = canonical(payload), res["raw_response"].encode()
    check(digest(encoded) == req["payload_sha256"] and len(encoded) == req["serialized_bytes"], f"Request mismatch at {call}")
    check(digest(raw) == res["raw_response_sha256"] and len(raw) == res["raw_response_bytes"], f"Response mismatch at {call}")
    check(payload["model"] == model and payload["temperature"] == 0 and not payload["enable_thinking"], f"Settings mismatch at {call}")
    body = json.loads(raw)
    choice, = body["choices"]
    check(choice["finish_reason"] == "stop" and choice["message"]["role"] == "assistant", f"Incomplete response at {call}")
    action = json.loads(choice["message"]["content"])
    usage = body["usage"]
    counts = {k: usage[k] for k in TOKEN_FIELDS[:3]}
    counts["cached_tokens"] = usage["prompt_tokens_details"]["cached_tokens"]
    check(all(type(v) is int and v >= 0 for v in counts.values()) and
          counts["prompt_tokens"] + counts["completion_tokens"] == counts["total_tokens"] and
          counts["cached_tokens"] <= counts["prompt_tokens"], f"Invalid token counts at {call}")
    return payload["messages"], action, counts


def budget(record, wire, limit):
    charged = record["older_charged_bytes"]
    check(record["older_budget_limit"] == limit and 0 <= charged <= limit, "Recorded budget exceeded")
    check(charged == record.get("older_output_bytes", 0), "Older evidence charges differ")
    projected = [m["content"][len(TOOL_PREFIX):] for m in wire if m["role"] == "user"
                 and m["content"].startswith(TOOL_PREFIX + NOTICE)]
    if record["budget_active"]:
        check(len(projected) == 1 and len(projected[0].encode()) == charged, "Encoded evidence charge differs from receipt")
    else:
        check(not projected, "Inactive selection unexpectedly has a selected evidence body")
    return charged


def inspect_cell(out, key, row, question, initial, limit):
    model, repeat, _, task_id, arm = key.split("/")
    folder = out / key
    trial = folder / "trials" / f"{task_id}--{arm}"
    task, = read(folder / "tasks.json")
    ledger = read(folder / "usage.json")
    audit = read(folder / "audit.json")
    result = read(trial / "result.json")
    score = result["score"]
    summary, = read(folder / "summary.json")["trials"]
    check(summary == score and row == dict(score, id=task_id, model=model, repeat=int(repeat)), "Saved scores differ")
    check(audit["status"] == "passed" and audit["new_model_requests"] == 0 and ledger["accounting_complete"],
          "Missing completed replay or provider accounting")
    name = task["main"]
    body = task["files"][name]
    source = (ROOT / question["source"]).resolve(strict=True)
    check(source.is_relative_to(ROOT) and task["source"] == question["source"] and
          digest(source.read_bytes()) == task["source_sha256"] == question["source_pin"]["sha256"],
          "Pinned source bytes differ")
    check(task["question"] == question["question"] and task["facts"] == question["facts"] and
          body == source.read_text(encoding="utf-8"), "Task or runtime source text differs from frozen input")
    facts = [[set(range(start, end + 1)) for start, end in field["spans"]] for field in question["facts"]]
    records = result["records"]
    check(len(records) == row["requests"] == len(list(trial.glob("call-*"))) and records, "Missing request/record")
    first = records[0]
    seen = lines(first, "observed", name)
    check(seen == set(range(1, len(body.splitlines()) + 1)) and len(seen) == initial["seen_line_count"], "Initial source incomplete")
    check(lines(first, "last_observation", name) == set(range(1, 9)), "Latest initial read changed")
    visible = seen - lines(first, "hidden", name)
    facts_visible = ["visible" if covered(fact, visible) else "hidden" for fact in facts]
    check(initial["facts"] == facts_visible == score["first_support"] and initial["native_hash"] == first["native_hash"]
          and initial["charged"] == first["older_charged_bytes"] and initial["limit"] == limit
          and initial["active"] == first["budget_active"], "Initial coverage or charge mismatch")
    totals = Counter()
    actions = Counter()
    recovery_steps = []
    charges = []
    latest_fingerprint = None
    final_answer = None
    for i, record in enumerate(records):
        wire, action, counts = receipt(trial, i + 1, model)
        charges.append(budget(record, wire, limit))
        if i == 0:
            encoded = canonical(wire)
            check(digest(encoded) == initial["digest"] and len(encoded) == initial["initial_bytes"],
                  "Live first request differs from preflight")
            check(wire[-1]["role"] == "user" and wire[-1]["content"].startswith(TOOL_PREFIX), "Missing latest tool result")
            latest_fingerprint = digest(canonical(wire[-1]))
        totals.update(counts)
        kind = action["action"]
        actions[kind] += 1
        if kind == "answer" and i == len(records) - 1:
            final_answer = action["text"]
        if kind in ("read_file", "grep"):
            recovered = None if i + 1 == len(records) else annotate_recovery(record, records[i+1], name, facts)
            recovery_steps.append({"step": i + 1, "action": kind, "recovered_fields": recovered})
    check(charges == score["older_charged_bytes"] and dict(actions) == score["actions"], "Budget or action counts differ")
    check(len(records) == ledger["attempted_requests"] == ledger["responses"] == audit["usage"]["requests"],
          "Audit request count mismatch")
    for k in TOKEN_FIELDS:
        check(totals[k] == score["tokens"][k] == ledger["reported_" + k] == audit["usage"][k], f"Usage mismatch: {k}")
    recovered_actions = [event["recovered_fields"] for event in recovery_steps if event["recovered_fields"] is not None]
    terminal = len(recovery_steps) - len(recovered_actions)
    any_count = sum(bool(fields) for fields in recovered_actions)
    second_count = sum(2 in fields for fields in recovered_actions)
    check(len(recovery_steps) == score["retrievals"] and any_count == score["evidence_rereads"] and
          terminal == score["terminal_unmeasured"], "Recovery counts differ from saved score")
    answered = score["stop"] == "answer"
    check(not answered or final_answer == score["answer"], "Final answer differs from raw action")
    fields = [] if not answered else [s.strip().strip("`'\"").strip() for s in final_answer.split("|")]
    matches = [i < len(fields) and fields[i] in {f["answer"], *f["aliases"]} for i, f in enumerate(question["facts"])]
    correct = len(fields) == 2 and all(matches)
    check(correct == score["correct"] and (not answered or matches == score["field_correct"]), "Answer grading differs")
    return dict(id=task_id, project=question["project"], repeat=int(repeat), arm=arm, runs=1,
                second_initial_visible=int(facts_visible[1]=="visible"), both_initial_visible=int(facts_visible==["visible","visible"]),
                correct=int(correct),
                first_correct=int(matches[0]), second_correct=int(matches[1]), lookups=len(recovery_steps),
                annotated_recoveries=any_count, second_recoveries=second_count, cells_with_annotated_recovery=int(any_count > 0),
                cells_with_second_recovery=int(second_count > 0), terminal_lookup_unobserved=terminal, requests=len(records),
                **dict(totals), first_support=facts_visible, first_charged=charges[0], max_charged=max(charges),
                latest_initial_digest=latest_fingerprint, recovery_steps=recovery_steps)


def aggregate(cells):
    return {name: sum(cell[name] for cell in cells) for name in METRICS}


def compare_arms(cells):
    arms = {a: aggregate([c for c in cells if c["arm"] == a]) for a in ARMS}
    a, b = (arms[name] for name in ARMS)
    return {**arms, "difference": {k: b[k]-a[k] for k in METRICS}}


def analyze(out):
    plan = read(out / "plan.json")
    raw_questions = (out / "questions.json").read_bytes()
    check(digest(raw_questions) == plan["questions_sha256"] and json.loads(raw_questions) == plan["questions"],
          "Frozen question bank changed")
    model, = plan["models"]
    check(tuple(plan["arms"]) == ARMS and plan["budget"] == BUDGET, "Unexpected arms or budget")
    questions = indexed(plan["questions"], ["id"])
    initial = indexed(read(out / "preflight.json"), ["id", "arm"])
    rows = indexed(read(out / "comparison.json")["rows"], ["id", "repeat", "arm"])
    keys = [(q, r, a) for q, in questions for r in range(1,plan["repeats"]+1) for a in ARMS]
    paths = [f"{model}/{r}/continued/{q}/{a}" for q,r,a in keys]
    check(set(rows) == set(keys) and set(initial) == {(q,a) for q,r,a in keys} and
          len(plan["cells"]) == len(paths) and set(plan["cells"]) == set(paths), "Incomplete experimental grid")
    cells = []
    pairs = []
    visibility = Counter({"both_visible":0,"whole_only":0,"facet_only":0,"neither_visible":0})
    for (q, r, a), path in zip(keys, paths, strict=True):
        try:
            cells.append(inspect_cell(out,path,rows[q,r,a],questions[q,],initial[q,a],BUDGET))
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    task_totals, projects, by_repeat = {}, defaultdict(list), defaultdict(list)
    for q, in questions:
        task_cells = [c for c in cells if c["id"] == q]
        check(len({c["latest_initial_digest"] for c in task_cells}) == 1 and
              initial[q,ARMS[0]]["native_hash"] == initial[q,ARMS[1]]["native_hash"], "Unmatched starting state: " + q)
        # Initial visibility is deterministic and therefore counted once per question.
        whole_vis, facet_vis = [initial[q,a]["facts"][1] == "visible" for a in ARMS]
        visibility[{(True,True):"both_visible",(True,False):"whole_only",(False,True):"facet_only",
                    (False,False):"neither_visible"}[whole_vis,facet_vis]] += 1
        task_totals[q] = compare_arms(task_cells)
        projects[questions[q,]["project"]].extend(task_cells)
        for r in range(1,plan["repeats"]+1):
            paired = [c for c in task_cells if c["repeat"] == r]
            by_repeat[r].extend(paired)
            pair = {"project":questions[q,]["project"], "id":q, "repeat":r,
                    "whole_second_initial_visible":int(whole_vis),"facet_second_initial_visible":int(facet_vis)}
            for group,measurements in compare_arms(paired).items():
                pair.update({f"{group}_{k}":v for k,v in measurements.items()})
            pairs.append(pair)
    left, right = visibility["whole_only"], visibility["facet_only"]
    n = left + right
    probability = min(1.0, 2 * sum(comb(n,k) for k in range(min(left,right)+1)) / 2**n)
    return dict(model=model, budget=BUDGET, questions=len(questions), repeats=plan["repeats"], cells=len(cells),
                difference_definition="facet_rr minus whole_bm25", overall=compare_arms(cells),
                by_project={p:compare_arms(v) for p,v in projects.items()},
                by_repeat={r:compare_arms(v) for r,v in by_repeat.items()}, by_task=task_totals,
                paired_initial_second_visibility={**visibility,"discordant_questions":n,"two_sided_exact_sign_p":probability,
                    "unit":"One deterministic observation per question, without pooling repetitions. P=1 for zero discordance."},
                terminal_note="Every grep/read_file is counted as a lookup. For a final lookup without a following "
                    "projection, recovered_fields is null and its recovery status is unobservable. Recovery counts "
                    "include observed actions only. Each matching tool action contributes at most once per metric.",
                audited_cells=cells, paired=pairs)


def atomic_write(path, text):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", newline="") as temp:
        temp.write(text)
        filename = Path(temp.name)
    filename.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    out = cli.parse_args().run.resolve()
    report = analyze(out)
    rows = report["paired"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(out/"paired-tasks.csv", buffer.getvalue())
    atomic_write(out/"paired-analysis.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Reconciled {report['cells']} cells and {len(rows)} matched pairs.")


if __name__ == "__main__":
    main()
