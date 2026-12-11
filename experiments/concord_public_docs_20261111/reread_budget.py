"""Predeclared stress check after observing saturation in the 2400-byte primary condition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import reread_eval as e, reread_results


LIMITS=(600,1200,1800,2400)
LIVE_LIMIT=1200


def prepare(out,parent):
    original=e.N.load(parent/"plan.json")
    keys=[key for key in original["cells"] if key.split("/")[1:3]==["1","continued"]
          and key.split("/")[-1] in ("coverage","cost")]
    out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve()
    snap=out/"code_snapshot"
    ref=e.N.load(parent/keys[0]/"protocol.json")
    hashes={**ref["source_hashes"],str(source.relative_to(e.ROOT)):e.N.sha(source)}
    for filename,digest in hashes.items():
        file=e.ROOT/filename
        if e.N.sha(file)!=digest:
            raise ValueError("Frozen code changed")
        target=snap/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(file.read_bytes())
    for key in keys:
        old=parent/key
        folder=out/key
        folder.mkdir(parents=True)
        (folder/"tasks.json").hardlink_to(old/"tasks.json")
        (folder/"code_snapshot").symlink_to(snap,target_is_directory=True)
        e.N.save(folder/"protocol.json",{**e.N.load(old/"protocol.json"),"source_hashes":hashes,
                                       "supplemental_older_byte_budget":LIVE_LIMIT})
    e.N.save(out/"plan.json",{**original,"cells":keys,"primary":"Supplement after the Max primary cohort. "
        "One repetition per model, all twelve questions with the identical continued history. "
        "Live budget chosen before inspecting the sweep: half of the original budget. No refit or new sampling.",
        "limits":LIMITS,"live_limit":LIVE_LIMIT})


def sweep(out):
    plan=e.N.load(out/"plan.json")
    rows=[]
    with TemporaryDirectory() as tmp:
        for lim in LIMITS:
            for key in plan["cells"]:
                model,rep,history,task_id,arm=key.split("/")
                if model!=plan["models"][0]:
                    continue
                task,=e.N.load(out/key/"tasks.json")
                with patch.object(e.reread_cost,"BUDGET",lim),patch.object(e.base.whole_section,"Projection",e.reread_cost.Projection):
                    _,(r,)=e.base.replay_path(task,[dict(action="answer",text="offline",range=None,path=None)],
                                              arm,Path(tmp)/str(lim)/task_id/arm)
                visible=e.expand(r,"observed",task["main"])-e.expand(r,"hidden",task["main"])
                rows.append({"limit":lim,"id":task_id,"arm":arm,"charged":r["older_output_bytes"],
                             "full_support":all(e.supported(f,visible) for f in task["fact_lines"]),
                             "missing":[i for i,f in enumerate(task["fact_lines"]) if not e.supported(f,visible)]})
    e.N.save(out/"sweep.json",{"new_model_requests":0,"rows":rows})


def run(folder):
    with patch.object(e.reread_cost,"BUDGET",LIVE_LIMIT):
        reread_results.finish(folder)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","sweep","live","compare"))
    cli.add_argument("out",type=Path)
    cli.add_argument("--parent",type=Path)
    args=cli.parse_args()
    out=args.out.resolve()
    if args.action=="prepare":
        prepare(out,args.parent.resolve())
    elif args.action=="sweep":
        sweep(out)
    elif args.action=="live":
        keys=e.N.load(out/"plan.json")["cells"]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run,[out/key for key in keys]))
    else:
        with patch.object(e.reread_cost,"BUDGET",LIVE_LIMIT):
            reread_results.compare(out)
