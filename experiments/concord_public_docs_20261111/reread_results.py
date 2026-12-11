"""Account for provider-billed invalid actions without replacing or retrying failed trials."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import reread_eval as e, reread_ledger, structure_analysis


MODEL_ACTION_ERRORS=("ValueError: Action fields do not match ", "ValueError: Unknown documentation path: ")


def finish(folder):
    if (folder/"failure.json").exists():
        return
    try:
        reread_ledger.run_cell(folder)
    except RuntimeError:
        if not (folder/"failure.json").exists():
            raise
        error=e.N.load(folder/"failure.json")["error"]
        if not error.startswith(MODEL_ACTION_ERRORS):
            raise
        print("Recorded failed model action:",folder.relative_to(folder.parents[4]),flush=True)


def invalid(folder):
    protocol,(task,)=e.pilot.load_frozen(folder)
    arm,=protocol["arms"]
    failure=e.N.load(folder/"failure.json")["error"]
    if not failure.startswith(MODEL_ACTION_ERRORS):
        raise ValueError("Unadjudicated failure: "+failure)
    ledger=e.N.load(folder/"usage.json")
    if ledger["attempted_requests"]!=ledger["responses"] or not ledger["failed"]:
        raise ValueError("Incomplete response ledger")
    trial=folder/"trials"/(task["id"]+"--"+arm)
    count=ledger["responses"]
    wires,actions=structure_analysis.read_trace(trial,count)
    totals=Counter()
    for i in range(1,count+1):
        call=trial/f"call-{i}"
        q=e.N.load(call/"requests.jsonl")
        r=e.N.load(call/"responses.jsonl")
        if (e.pilot.digest(e.pilot.canonical(q["payload"]).decode())!=q["payload_sha256"]
                or e.pilot.digest(r["raw_response"])!=r["raw_response_sha256"]):
            raise ValueError("Provider trace hash mismatch")
        raw=e.N._strict_json(r["raw_response"])
        usage=raw["usage"]
        if e.pilot.parse(raw,e.partial.SCHEMA)!=actions[i-1]:
            raise ValueError("Saved action differs")
        totals.update({k:usage[k] for k in ("prompt_tokens","completion_tokens","total_tokens")})
        totals.update(cached_tokens=e.pilot.strict_usage(usage))
    if any(ledger["reported_"+k]!=v for k,v in totals.items()):
        raise ValueError("Provider totals do not reconcile")
    # Recover only the diagnostics emitted before the original exception, at the original request boundary.
    seen=[]
    class Capture(e.reread_cost.Projection):
        def __call__(self,messages,**kwargs):
            sent=super().__call__(messages,**kwargs)
            seen.append(self.records[-1])
            return sent
    position=0
    def chat(messages,tools):
        nonlocal position
        if e.partial.wire_messages(messages)!=wires[position]:
            raise ValueError("Invalid-action path did not replay")
        position+=1
        action=e.partial.action(actions[position-1],position)
        return e.pilot.LLMResponse("",[action],usage=e.pilot.TokenUsage(0,0,0))
    with TemporaryDirectory() as temp,patch.object(e.base.whole_section,"Projection",Capture):
        try:
            e.base.run_trial(task,arm,Path(temp)/task["id"],chat)
        except ValueError as error:
            if position!=count or type(error).__name__+": "+str(error)!=failure:
                raise
        else:
            raise ValueError("The terminal error failed to recur")
    records=seen[len(task["reads"]):]
    if len(records)!=count:
        raise ValueError("Invalid-action diagnostics length differs")
    evidence_rereads=hidden_rereads=reads=0
    name=task["main"]
    for i,a in enumerate(actions[:-1]):
        if a["action"] not in ("grep","read_file"):
            continue
        reads+=1
        obtained=e.expand(records[i+1],"last_observation",name)
        hidden=e.expand(records[i],"hidden",name)
        before=e.expand(records[i],"observed",name)
        hidden_rereads+=bool(hidden & obtained)
        evidence_rereads+=any(e.supported(f,before) and not e.supported(f,before-hidden)
                              and e.supported(f,obtained) for f in task["fact_lines"])
    initial=e.expand(records[0],"observed",name)
    visible=initial-e.expand(records[0],"hidden",name)
    row={"arm":arm,"source_project":task["source_project"],"category":task["category"],"correct":False,
         "stop":"invalid_action","answer":None,"error":failure,"tokens":dict(totals),"requests":count,
         "retrievals":reads,"evidence_rereads":evidence_rereads,"any_hidden_rereads":hidden_rereads,
         "activated":any(r["budget_active"] for r in records),"terminal_unmeasured":0,
         "initial_missing":[i for i,f in enumerate(task["fact_lines"]) if e.supported(f,initial) and
                            not e.supported(f,visible)]}
    return row


def compare(out):
    plan=e.N.load(out/"plan.json")
    rows=[]
    groups=defaultdict(Counter)
    for key in plan["cells"]:
        model,rep,history,task_id,arm=key.split("/")
        folder=out/key
        if (folder/"failure.json").exists():
            row=invalid(folder)
        else:
            row,=e.N.load(folder/"summary.json")["trials"]
            a=e.N.load(folder/"audit.json")
            u=e.N.load(folder/"usage.json")
            if not u["accounting_complete"] or a["status"]!="passed" or a["usage"]["requests"]!=row["requests"]:
                raise ValueError("Incomplete audit: "+key)
            if u["reported_total_tokens"]!=row["tokens"]["total_tokens"]:
                raise ValueError("Ledger mismatch")
        rows.append({**row,"model":model,"repeat":int(rep),"history":history,"id":task_id})
        groups["/".join((model,history,arm))].update(runs=1,correct=row["correct"],requests=row["requests"],
            tokens=row["tokens"]["total_tokens"],retrievals=row["retrievals"],marked_rereads=row["evidence_rereads"],
            any_hidden_rereads=row["any_hidden_rereads"],initial_missing=len(row["initial_missing"]),
            activated=row["activated"],invalid=row["stop"]=="invalid_action",terminal_unmeasured=row["terminal_unmeasured"])
    e.N.save(out/"comparison.json",{"groups":groups,"rows":rows,
        "invalid_action_accounting":"Terminal model contract errors score zero. All original response hashes, "
                                    "provider usage, input wires and the original exception were validated offline.",
        "audit_source_sha256":{p.name:e.N.sha(p) for p in (Path(__file__),Path(reread_ledger.__file__))}})
    for key,group in sorted(groups.items()):print(key,dict(group))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("finish","compare"))
    cli.add_argument("out",type=Path)
    cli.add_argument("subset",nargs="?")
    args=cli.parse_args()
    out=args.out.resolve()
    if args.command=="finish":
        keys=[k for k in e.N.load(out/"plan.json")["cells"] if args.subset is None or k.startswith(args.subset+"/")]
        if not keys:
            raise ValueError("Empty subset")
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(finish,[out/k for k in keys]))
    else:
        compare(out)
