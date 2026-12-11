"""Separate changed input size from changed model actions on the coverage arm's recorded paths."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse

from . import reread_eval as e, structure_analysis


def analyze(out):
    plan=e.N.load(out/"plan.json")
    limit=plan.get("live_limit",2400)
    comparison=e.N.load(out/"comparison.json")
    rows={(r["model"],r["repeat"],r["history"],r["id"],r["arm"]):r for r in comparison["rows"]}
    pairs=[]
    groups=defaultdict(Counter)
    with TemporaryDirectory() as temp,patch.object(e.reread_cost,"BUDGET",limit),patch.object(
            e.base.whole_section,"Projection",e.reread_cost.Projection):
        for key,baseline in rows.items():
            model,rep,history,task_id,arm=key
            if arm!="coverage":
                continue
            other=rows[model,rep,history,task_id,"cost"]
            folder=out/model/str(rep)/history/task_id
            initial=[]
            for a in ("coverage","cost"):
                path=folder/a/"trials"/(task_id+"--"+a)/"call-1/requests.jsonl"
                initial.append(e.N.load(path)["payload_sha256"])
            info={"project":baseline["source_project"],"model":model,"repeat":rep,"history":history,"id":task_id,
                  "identical_start":initial[0]==initial[1],"live_token_difference":
                  other["tokens"]["total_tokens"]-baseline["tokens"]["total_tokens"],
                  "paired_correct":(baseline["correct"],other["correct"])}
            group=groups[history]
            group.update(pairs=1,identical_start=info["identical_start"])
            if baseline["stop"]=="invalid_action":
                group.update(invalid_coverage_paths=1)
            else:
                task,=e.N.load(folder/"coverage/tasks.json")
                path=folder/"coverage/trials"/(task_id+"--coverage")
                original,actions=structure_analysis.read_trace(path,baseline["requests"])
                projected={}
                for candidate in ("coverage","cost"):
                    wire,records=e.base.replay_path(task,actions,candidate,Path(temp)/model/str(rep)/history/task_id/candidate)
                    if candidate=="coverage" and wire!=original:
                        raise ValueError("Coverage actions did not reproduce recorded requests")
                    if any(r.get("budget_active") and r["older_output_bytes"]>limit for r in records):
                        raise ValueError("Budget exceeded on a replayed request")
                    projected[candidate]=wire
                sizes={a:sum(len(e.pilot.canonical(w)) for w in ws) for a,ws in projected.items()}
                changed=sum(a!=b for a,b in zip(projected["coverage"],projected["cost"],strict=True))
                info.update(fixed_path_bytes=sizes,changed_requests=changed)
                group.update(fixed_paths=1,coverage_bytes=sizes["coverage"],cost_bytes=sizes["cost"],
                             compared_requests=len(original),changed_requests=changed)
            pairs.append(info)
    e.N.save(out/"paired-analysis.json",{"limit":limit,"new_model_requests":0,"groups":groups,"pairs":pairs})
    for key,value in groups.items():print(key,dict(value))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    analyze(cli.parse_args().out.resolve())
