"""Continue from two earlier agents' actual read actions on the same project."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import closing_eval as base, ownership_eval, partial, partial_sections, pilot, structure_analysis


N = pilot.native
ARCHIVES = {
    "mdbook": "concord-overlap-holdout-20261113-v1",
    "pdm": "concord-overlap-holdout-20261113-v1",
    "mkdocs-material": "concord-generalization-20261113-v1",
    "duckdb": "concord-generalization-20261113-v1",
}


def prior_actions(project, files):
    archive = base.ROOT / "runs" / ARCHIVES[project]
    task_ids = N.load(archive / "plan.json")["projects"][project][:2]
    actions, observed = [], []
    for task_id in task_ids:
        folder = archive / project / task_id
        if (folder / "stock").is_dir():
            folder = folder / "stock"
        if N.load(folder / "audit.json")["status"] != "passed":
            raise ValueError("Archived trajectory has no passing audit")
        task, = N.load(folder / "tasks.json")
        if files != task["files"]:
            raise ValueError("Handoff source snapshot changed")
        row, = [r for r in N.load(folder / "summary.json")["trials"] if r["arm"] == "stock"]
        wires, steps = structure_analysis.read_trace(folder / "trials" / (task_id+"--stock"), row["requests"])
        if steps[-1]["action"] != "answer" or any(s["action"] not in ("grep","glob","read_file") for s in steps[:-1]):
            raise ValueError("Archive lacks a complete tool sequence: " + task_id)
        contents = [m["content"] for m in wires[-1] if m["role"] == "user"
                    and m["content"].startswith(structure_analysis.TOOL_RESULT)]
        if len(contents) != len(steps)-1:
            raise ValueError("Tool messages missing: " + task_id)
        actions.extend(steps[:-1])
        observed.extend(pilot.digest(value) for value in contents)
    return {"archive":archive.name,"task_ids":task_ids,"actions":actions,"stock_observations":observed}


def run_trial(task, arm, root, chat):
    prior = task["prior"]
    calls = [partial.action(a,-i) for i,a in enumerate(prior["actions"],1)]
    remaining = iter(calls)
    def continue_chat(messages, tools):
        step = next(remaining, None)
        if step is not None:
            return pilot.LLMResponse("",[step],usage=pilot.TokenUsage(0,0,0))
        if arm == "stock":
            wire = partial.wire_messages(messages)
            observed = [pilot.digest(m["content"]) for m in wire if m["role"]=="user"
                        and m["content"].startswith(structure_analysis.TOOL_RESULT)]
            if observed[:len(calls)] != prior["stock_observations"]:
                raise ValueError("Inherited passages differ from archived model-visible bytes")
        return chat(messages,tools)
    with patch.object(partial_sections,"Projection",base.whole_section.Projection), patch.object(
            ownership_eval,"MAX_EVENTS",ownership_eval.MAX_EVENTS+len(calls)):
        result, records = ownership_eval.run_trial(task,arm,root,continue_chat)
    for event, call in zip(result.events[:len(calls)],calls,strict=True):
        actual, = event.tool_calls
        if (actual.tool_name,actual.tool_args) != (call.name,call.arguments):
            raise ValueError("Inherited tool action changed")
    result.llm_call_count -= len(calls)
    del result.events[:len(calls)]
    return result,records[len(calls):]


def prepare(out, parent):
    plan = N.load(parent/"plan.json")
    source_cells = [k for k in plan["cells"] if k.split("/")[1]=="free"]
    out.mkdir(parents=True,exist_ok=False)
    module = Path(__file__).resolve()
    name = str(module.relative_to(base.ROOT))
    snapshot = out / "code_snapshot"
    first = N.load(parent/source_cells[0]/"protocol.json")
    code = {**first["source_hashes"],name:N.sha(module)}
    for filename, expected in code.items():
        source = base.ROOT / filename
        if N.sha(source) != expected:
            raise ValueError("Code differs: " + filename)
        target = snapshot / filename
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(source.read_bytes())
    ordered, cases = [], {}
    for key in source_cells:
        panel, _, task_id, arm = key.split("/")
        dest = "/".join((panel,"handoff",task_id,arm))
        ordered.append(dest)
        protocol, (task,) = pilot.load_frozen(parent/key)
        if task_id not in cases:
            prior = prior_actions(task["source_project"],task["files"])
            cases[task_id] = {**task,"prior":prior}
            with TemporaryDirectory() as tmp:
                def preflight(messages,tools):
                    step = partial.action({"action":"answer","text":"offline","path":None,"range":None},1)
                    return pilot.LLMResponse("",[step],usage=pilot.TokenUsage(0,0,0))
                run_trial(cases[task_id],"stock",Path(tmp)/task_id,preflight)
        folder = out/dest
        folder.mkdir(parents=True)
        N.save(folder/"tasks.json",[cases[task_id]])
        (folder/"code_snapshot").symlink_to(snapshot,target_is_directory=True)
        N.save(folder/"protocol.json",{**protocol,"source_hashes":code,
            "tasks_sha256":N.sha(folder/"tasks.json"),
            "scope":"Continuation after archived tooling activity on two prior questions. "
                    "Answers and prior questions are not supplied. Only marginal continuation calls are billed."})
    N.save(out/"plan.json",{"arms":base.ARMS,"cells":ordered,"questions":len(cases),
        "selection":"First two stock tasks in each project's previously frozen order, independent of answers, "
                    "read length and overlaps. Same new questions as the other two conditions. All arms inherit "
                    "identical actual tool actions. Old model decisions, questions and answers are not re-billed or sent.",
        "archives":ARCHIVES})
    print(f"Verified and froze {len(ordered)} handoffs",flush=True)


def run_cell(folder):
    with patch.object(base,"run_trial",run_trial):
        return base.cell(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","live","compare"))
    p.add_argument("out",type=Path)
    p.add_argument("--parent",type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    if args.command == "prepare":
        prepare(out,args.parent.resolve())
    elif args.command == "live":
        keys = N.load(out/"plan.json")["cells"]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_cell,[out/key for key in keys]))
    else:
        base.compare(out)
