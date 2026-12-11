"""Reserve the six remaining projects for an untuned archived-history transfer check."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import closing_eval as base, closing_handoff as handoff, structure_analysis


def verify_prefix(folder, name, files, scratch):
    _, (task,) = base.pilot.load_frozen(folder)
    if task["files"] != files:
        raise ValueError("Different source bytes for earlier run")
    trial = folder/"trials"/(name+"--stock")
    row = base.N.load(trial/"result.json")["score"]
    wires, actions = structure_analysis.read_trace(trial,row["requests"])
    replay, _ = base.replay_path(task,actions,"stock",scratch)
    if replay != wires or actions[-1]["action"] != "answer":
        raise ValueError("Archived stock path did not replay exactly: "+name)
    totals = Counter()
    for i in range(1,len(actions)+1):
        call = trial/f"call-{i}"
        q = base.N.load(call/"requests.jsonl")
        r = base.N.load(call/"responses.jsonl")
        if base.pilot.digest(base.pilot.canonical(q["payload"]).decode()) != q["payload_sha256"]:
            raise ValueError("Request digest mismatch")
        if base.pilot.digest(r["raw_response"]) != r["raw_response_sha256"]:
            raise ValueError("Response digest mismatch")
        usage = base.pilot.native._strict_json(r["raw_response"])["usage"]
        totals.update({k:usage[k] for k in ("prompt_tokens","completion_tokens","total_tokens")})
        totals.update(cached_tokens=base.pilot.strict_usage(usage),requests=1)
    if totals != row["tokens"]:
        raise ValueError("Archived stock usage mismatch")
    observed = [base.pilot.digest(m["content"]) for m in wires[-1] if m["role"]=="user"
                and m["content"].startswith(structure_analysis.TOOL_RESULT)]
    if len(observed)!=len(actions)-1 or any(a["action"] not in ("glob","grep","read_file") for a in actions[:-1]):
        raise ValueError("Incomplete archived observation sequence")
    return actions[:-1],observed


def prepare(out, parent):
    n = base.N
    reference, _ = base.pilot.load_frozen(parent/"A/handoff/fold-defaults/stock")
    module = Path(__file__).resolve()
    hashes = {**reference["source_hashes"],str(module.relative_to(base.ROOT)):n.sha(module)}
    out.mkdir(parents=True,exist_ok=False)
    snapshot = out/"code_snapshot"
    for filename, expected in hashes.items():
        file = base.ROOT/filename
        if n.sha(file)!=expected:
            raise ValueError("Code differs: "+filename)
        target=snapshot/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(file.read_bytes())
    cells, projects = [], {}
    with TemporaryDirectory() as scratch:
        for archive in sorted(set(handoff.ARCHIVES.values())):
            root=base.ROOT/"runs"/archive
            for project, task_ids in n.load(root/"plan.json")["projects"].items():
                if project in handoff.ARCHIVES:
                    continue
                first, second, current = task_ids[:3]
                task, = n.load(root/project/current/"tasks.json")
                prior={"archive":archive,"task_ids":[first,second],"actions":[],"stock_observations":[]}
                for name in (first,second):
                    folder=root/project/name
                    if (folder/"stock").is_dir():
                        folder=folder/"stock"
                    actions,observed=verify_prefix(folder,name,task["files"],Path(scratch)/name)
                    prior["actions"].extend(actions)
                    prior["stock_observations"].extend(observed)
                task={**task,"reads":[],"prior":prior,"panel":"D"}
                shift=len(projects)%len(base.ARMS)
                projects[project]=[first,second,current]
                for arm in base.ARMS[shift:]+base.ARMS[:shift]:
                    key="/".join(["D","handoff",current,arm])
                    cells.append(key)
                    folder=out/key
                    folder.mkdir(parents=True)
                    (folder/"code_snapshot").symlink_to(snapshot,target_is_directory=True)
                    n.save(folder/"tasks.json",[task])
                    n.save(folder/"protocol.json",{**reference,"source_hashes":hashes,"tasks_sha256":n.sha(folder/"tasks.json"),
                        "arms":{arm:arm},"trials":[{"project":0,"arm":arm}]})
    n.save(out/"plan.json",{"questions":len(projects),"projects":projects,"arms":base.ARMS,"cells":cells,
        "selection":"Every remaining project from the same two frozen collections. First two original "
                    "stock trajectories provide the actual tool actions; third original prompt is the new "
                    "continuation. No new project or question authorship is claimed. Selection ignores earlier "
                    "scores and activation. No change to the policy, scorer, model or action budget."})
    print(f"{len(projects)} projects, {len(cells)} trajectories frozen",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("parent",type=Path)
    args=p.parse_args()
    prepare(args.out.resolve(),args.parent.resolve())
