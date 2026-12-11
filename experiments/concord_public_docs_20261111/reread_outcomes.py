"""Check terminal tool responses and identify divergence under identical live inputs."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse

from . import reread_eval as e, structure_analysis


def endpoint_read(folder,row):
    _,(task,)=e.pilot.load_frozen(folder)
    path=folder/"trials"/(task["id"]+"--"+row["arm"])
    record=e.N.load(path/"result.json")["records"][-1]
    _,actions=structure_analysis.read_trace(path,row["requests"])
    call=e.partial.action(actions[-1],len(actions))
    if call.name not in ("read_file","grep") or row["stop"]!="max_events":
        raise ValueError("Unexpected terminal action")
    with TemporaryDirectory() as directory:
        root=Path(directory)
        for name,data in task["files"].items():
            (root/name).write_bytes(data.encode())
        runtime=e.N.BlockContextRuntime(root)
        workspace=e.partial.Workspace(root,task["files"],runtime)
        result=getattr(workspace,call.name)(**call.arguments)
        blocks=(result.block,) if result.block is not None else result.blocks
        got=set()
        for block in blocks:
            ref,=block.source_set
            if ref.object_id==task["main"]:
                got.update(range(ref.span.start_line,ref.span.end_line+1))
    seen=e.expand(record,"observed",task["main"])
    hidden=e.expand(record,"hidden",task["main"])
    restored=any(e.supported(f,seen) and not e.supported(f,seen-hidden) and
                 any(set(range(a,b+1))<=got and hidden.intersection(range(a,b+1)) for a,b in f)
                 for f in task["fact_lines"])
    return {"restored_marked":restored,"restored_any":bool(hidden & got),"action":call.name}


def analyze(root):
    data=e.N.load(root/"comparison.json")
    terminal,by_key={},{}
    for row in data["rows"]:
        model,rep,h,tid,arm=(row[k] for k in ("model","repeat","history","id","arm"))
        key="/".join((model,str(rep),h,tid,arm))
        if row["terminal_unmeasured"]:
            terminal[key]=endpoint_read(root/key,row)
        by_key[key]=row
    pairs=[]
    grouped=defaultdict(Counter)
    for key,baseline in by_key.items():
        if baseline["arm"]!="coverage":
            continue
        parent=key.rsplit("/",1)[0]
        other=by_key[parent+"/cost"]
        traces={}
        for row in (baseline,other):
            arm=row["arm"]
            trial=root/parent/arm/"trials"/(row["id"]+"--"+arm)
            traces[arm]=structure_analysis.read_trace(trial,row["requests"])
        original,actions=traces["coverage"]
        modified,alternates=traces["cost"]
        first="same"
        for a,b,x,y in zip(original,modified,actions,alternates):
            if a!=b:
                first="different_input"
                break
            if x!=y:
                first="same_input_different_action"
                break
        if first=="same" and len(original)!=len(modified):
            raise ValueError("Length divergence without earlier input or action difference")
        diff=other["tokens"]["total_tokens"]-baseline["tokens"]["total_tokens"]
        grouped[baseline["history"]+"/"+first].update(pairs=1,token_delta=diff)
        pairs.append({"pair":parent,"first":first,"same_initial_input":original[0]==modified[0],"token_delta":diff})
    e.N.save(root/"outcome-audit.json",{"new_model_requests":0,"terminal_reads":terminal,"paired_first_difference":pairs,
        "groups":grouped,"note":"First divergence diagnoses potential attribution; it does not establish "
                               "a causal token effect after subsequent actions diverge."})
    print("Terminal reads",terminal)
    for k,v in sorted(grouped.items()):print(k,dict(v))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    analyze(cli.parse_args().out.resolve())
