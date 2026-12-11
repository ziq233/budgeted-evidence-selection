"""Four-arm Concord experiments with separately frozen task panels and histories."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, generalization_eval, overlap_holdout, ownership_eval, partial, partial_sections
from . import pilot, projection_replay, section_rank, structure_analysis, whole_section


ROOT = benefit_eval.ROOT
N = pilot.native
ARMS = whole_section.ARMS
QUESTIONS = Path(__file__).with_name("closing_questions.json")
REFERENCE = ROOT / "runs/concord-section-rank-20261111-v1"


def run_trial(task, arm, workspace, chat):
    projector = section_rank.Projection if arm == "section_rank" else whole_section.Projection
    if task.get("reads"):
        with patch.object(benefit_eval.simplified, "Projection", projector):
            return benefit_eval.run_trial(task, arm, workspace, chat)
    with patch.object(partial_sections, "Projection", projector):
        return ownership_eval.run_trial(task, arm, workspace, chat)


def score(task, arm, result, records, usage):
    row = generalization_eval.score(task, arm, result, records, usage)
    row["merge_requests"] = sum(bool(record.get("removed_excerpts")) for record in records)
    row["both_requests"] = sum(bool(record.get("removed_excerpts") and record.get("tree_reads")) for record in records)
    return row


def prepare(out):
    reference, _ = pilot.load_frozen(REFERENCE)
    cfg = pilot.load_config()
    cfg.require_model()
    if (cfg.model, cfg.base_url) != (reference["model"], reference["base_url"]):
        raise ValueError("Historical model or endpoint differs")
    archives, _ = generalization_eval.load_questions()
    archives.update({k: v[0] for k, v in overlap_holdout.load_questions().items()})
    definitions = N.load(QUESTIONS)
    out.mkdir(parents=True, exist_ok=False)
    code = dict(reference["source_hashes"])
    for file in (Path(__file__), QUESTIONS, Path(whole_section.__file__), Path(generalization_eval.__file__),
                 Path(projection_replay.__file__), Path(overlap_holdout.__file__)):
        code[str(file.resolve().relative_to(ROOT))] = N.sha(file)
    snapshot = out / "code_snapshot"
    for name, digest in code.items():
        if N.sha(ROOT / name) != digest:
            raise ValueError("Code differs: " + name)
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    cells = []
    for index, q in enumerate(definitions):
        files = archives[q["source_project"]][0]["files"]
        if not all(any(marker in text for text in files.values()) for marker in q["support"]):
            raise ValueError("Missing supporting passage: " + q["id"])
        for history in ("free", "continued"):
            reads = []
            if history == "continued":
                if q["category"] != "ordinary":
                    reads.extend([[q["main"], None, None], [q["main"], 1, 24]])
                reads.append([q["other"], 1, 12])
            task = {**q, "mode":"free", "accepted":[q["new"]], "reads":reads, "files":files}
            arm_start = (index + int(history == "continued")) % len(ARMS)
            for arm in ARMS[arm_start:] + ARMS[:arm_start]:
                key = "/".join([q["panel"], history, q["id"], arm])
                folder = out / key
                folder.mkdir(parents=True)
                N.save(folder / "tasks.json", [task])
                (folder / "code_snapshot").symlink_to(snapshot, target_is_directory=True)
                N.save(folder / "protocol.json", {**reference, "source_hashes":code,
                    "tasks_sha256":N.sha(folder/"tasks.json"), "max_requests":8, "budget_guard":180000,
                    "arms":{arm:arm}, "trials":[{"project":0,"arm":arm}],
                    "scope":"New question on an existing pinned public project. Source snapshot constant. "
                            "Common 8 model decisions; prescribed continuation reads use actual tools and cost "
                            "no model calls. Free condition begins with empty history."})
                cells.append(key)
    N.save(out / "plan.json", {"arms":ARMS,"cells":cells,"questions":len(definitions),
        "selection":"Two disjoint project panels, each with two explicit titles, an indirect question and a lookup. "
                    "Frozen together before any answers. Source projects seen before; these prompts newly authored.",
        "policy":"Only earlier full reads above 2400 bytes qualify. An explicit heading keeps that branch, its "
                 "ancestors and unopposed sections. Merge operates on the retained line intervals with frozen logic.",
        "metrics":["all correct, total reported tokens, retrievals, paired changes, tree/merge activations",
                   "separate freely chosen and prescribed starting histories", "failed and missing attempts reported"]})
    print(f"Frozen {len(cells)} runs across {len(definitions)} questions", flush=True)


def cell(folder):
    protocol = N.load(folder / "protocol.json")
    arm, = protocol["arms"]
    with patch.multiple(pilot, ARMS=(arm,), SCHEMA=partial.SCHEMA, action=partial.action,
                        serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
        if not (folder / "usage.json").exists():
            pilot.run(folder)
        if not (folder / "audit.json").exists():
            pilot.run(folder, replay=True)
    return folder.name


def panel(out, name):
    keys = [key for key in N.load(out / "plan.json")["cells"] if key.split("/")[0] == name]
    if not keys:
        raise ValueError("Unknown panel: " + name)
    # Separate processes isolate the original runner's module-level hook.
    with ProcessPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(cell, [out / key for key in keys]):
            pass


def compare(out):
    groups, rows = {}, []
    for key in N.load(out / "plan.json")["cells"]:
        panel_name, history, task_id, arm = key.split("/")
        folder = out / key
        if N.load(folder / "audit.json")["status"] != "passed":
            raise ValueError("Missing passing audit: " + key)
        row, = N.load(folder / "summary.json")["trials"]
        ledger = N.load(folder / "usage.json")
        if not ledger["accounting_complete"] or ledger["reported_total_tokens"] != row["tokens"]["total_tokens"]:
            raise ValueError("Usage mismatch: " + key)
        group = groups.setdefault(panel_name + "/" + history, {})
        group.setdefault(arm, Counter()).update(tasks=1, correct=row["correct"], tokens=row["tokens"]["total_tokens"],
            requests=row["requests"], retrievals=row["retrievals"], tree_tasks=bool(row["bound_requests"]),
            merge_tasks=bool(row["merge_requests"]), both_in_one_request=bool(row["both_requests"]))
        rows.append({"panel":panel_name,"history":history,"id":task_id,**row})
    for r in rows:
        folder = out / r["panel"] / r["history"] / r["id"]
        if r["history"] == "free":
            def initial(arm):
                return N.load(folder/arm/"trials"/(r["id"]+"--"+arm)/"call-1/requests.jsonl")["payload"]
            if initial(r["arm"]) != initial("stock"):
                raise ValueError("Different initial free-search request")
    N.save(out / "comparison.json", {"groups":groups,"rows":rows})
    print(groups, flush=True)


def replay_path(task, actions, arm, root):
    wires = []
    def chat(messages, tools):
        wires.append(partial.wire_messages(messages))
        action = partial.action(actions[len(wires)-1], len(wires))
        return pilot.LLMResponse("", [action], usage=pilot.TokenUsage(0,0,0))
    _, records = run_trial(task, arm, root, chat)
    if len(records) != len(actions):
        raise ValueError("Archived action count differs")
    return wires, records


def replay(out):
    groups, paths = {}, []
    with TemporaryDirectory(prefix="concord-closing-") as tmp:
        for index, (folder, task, batch, old_arm, count, seeded) in enumerate(projection_replay.load_trajectories()):
            if old_arm != "stock":
                continue
            archived, acts = structure_analysis.read_trace(folder/"trials"/(task["id"]+"--stock"),count)
            data = {arm:replay_path(task,acts,arm,Path(tmp)/str(index)/arm) for arm in (*ARMS,"section_rank")}
            if archived != data["stock"][0]:
                raise ValueError("Stock replay differs: " + task["id"])
            group = groups.setdefault(batch,{})
            for arm, (wires, records) in data.items():
                total = Counter(paths=1)
                for original, wire, record in zip(archived,wires,records,strict=True):
                    def evidence(w):
                        return [m["content"] for m in w if m["role"]=="user" and m["content"].startswith(structure_analysis.TOOL_RESULT)]
                    a,b=evidence(original),evidence(wire)
                    if len(a)!=len(b) or a[-1:]!=b[-1:] or any(x!=y for x,y in zip(original,wire,strict=True)
                        if x["role"]!="user" or not x["content"].startswith(structure_analysis.TOOL_RESULT)):
                        raise ValueError("Newest or non-evidence messages changed")
                    lost = [s for s in task["support"] if any(s in t for t in a) and not any(s in t for t in b)]
                    total.update(requests=1,bytes=len(pilot.canonical(wire)),lost=bool(lost),
                                 changed=(wire!=original),tree=bool(record.get("bindings")),merge=bool(record.get("removed_excerpts")))
                group.setdefault(arm,Counter()).update(total)
                paths.append({"batch":batch,"id":task["id"],"arm":arm,**total})
    N.save(out/"historical-replay.json", {"model_requests":0,"groups":groups,"rows":paths})
    print(groups, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("prepare","cell","panel","compare","replay"))
    cli.add_argument("out", type=Path)
    cli.add_argument("name", nargs="?")
    args = cli.parse_args()
    out = args.out.resolve()
    if args.command == "panel":
        panel(out,args.name)
    elif args.command == "cell":
        cell(out/args.name)
    elif args.command == "prepare":
        prepare(out)
    elif args.command == "compare":
        compare(out)
    else:
        replay(out)
