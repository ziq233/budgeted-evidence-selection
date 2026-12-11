"""Prospective paired evaluation of the marginal value of a reread-cost estimate."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import closing_eval as base, partial, pilot, reread_cost


N = pilot.native
ROOT = base.ROOT
SOURCES = ROOT/"runs/concord-reread-cost-sources-20261123"
DESIGN = ROOT/"runs/concord-reread-design-20261124/freeze.json"
QUESTIONS = Path(__file__).with_name("reread_questions.json")
REFERENCE = ROOT/"runs/concord-closing-boundary-20261123/C/continued/fold-and-print/stock"


def annotations(text, facts):
    """All literal occurrences of each annotated alternate passage, mapped to source lines."""
    spans = []
    for alternatives in facts:
        matches = set()
        for marker in alternatives:
            start = text.find(marker)
            if start<0:
                raise ValueError("Reference not found: "+marker)
            while start>=0:
                line = text.count("\n",0,start)+1
                matches.add((line,line+marker.count("\n")))
                start = text.find(marker,start+len(marker))
        spans.append(sorted(matches))
    return spans


def expand(record, field, name):
    return {i for lo,hi in record[field].get(name,[]) for i in range(lo,hi+1)}


def supported(fact, lines):
    return any(all(i in lines for i in range(a,b+1)) for a,b in fact)


def score(task, arm, result, records, usage):
    row = base.score(task,arm,result,records,usage)
    def fields(text):
        return [s.strip().strip("`'\"").strip() for s in text.strip().split("|")]
    answers, gold = fields(result.final_answer), fields(task["new"])
    row["correct"] = len(answers)==len(gold) and all(
        (a.lower()==b if b in ("yes","no") else a==b) for a,b in zip(answers,gold))
    row["answer"] = result.final_answer
    name = task["main"]
    facts = task["fact_lines"]
    omitted = []
    for rec in records:
        observed = expand(rec,"observed",name)
        visible = observed-expand(rec,"hidden",name)
        omitted.append([i for i,f in enumerate(facts) if supported(f,observed) and not supported(f,visible)])
    counters = Counter()
    for step,event in enumerate(result.events):
        call, = event.tool_calls
        if call.tool_name not in ("grep","read_file"):
            continue
        if step+1>=len(records):
            counters["terminal_unmeasured"]+=1
            continue
        previous = records[step]
        obtained = expand(records[step+1],"last_observation",name)
        hidden = expand(previous,"hidden",name)
        # A returned marker must overlap actually hidden source lines; mere topic similarity cannot count.
        restored = [i for i in omitted[step] if any(set(range(a,b+1))<=obtained and
                    hidden.intersection(range(a,b+1)) for a,b in facts[i])]
        counters["returned_omitted_fact"]+=bool(restored)
        counters["returned_omitted_lines"]+=bool(obtained & hidden)
    row.update(initial_missing=omitted[0], activated=any(r["budget_active"] for r in records),
               initial_active=records[0]["budget_active"], active_requests=sum(r["budget_active"] for r in records),
               evidence_rereads=counters["returned_omitted_fact"], any_hidden_rereads=counters["returned_omitted_lines"],
               terminal_unmeasured=counters["terminal_unmeasured"])
    return row


def run_trial(task,arm,root,chat):
    with patch.object(base.whole_section,"Projection",reread_cost.Projection):
        return base.run_trial(task,arm,root,chat)


def cell(folder):
    if (folder/"audit.json").exists():
        return
    protocol,tasks = pilot.load_frozen(folder)
    cfg = pilot.load_config()
    models = N.load(DESIGN)["models"]
    if cfg.model!=models[0] or protocol["model"] not in models or protocol["base_url"]!=cfg.base_url:
        raise ValueError("Model or endpoint configuration differs from the frozen plan")
    arm, = protocol["arms"]
    config = replace(cfg,model=protocol["model"])
    with patch.multiple(pilot,ARMS=(arm,),SCHEMA=partial.SCHEMA,action=partial.action,
                        serialized_messages=partial.wire_messages,run_trial=run_trial,score=score,
                        load_config=lambda:config):
        if not (folder/"usage.json").exists():
            pilot.run(folder)
        pilot.run(folder,replay=True)


def prepare(out):
    design=N.load(DESIGN)
    ref,_=pilot.load_frozen(REFERENCE)
    if N.sha(reread_cost.__file__)!=design["selector_sha256"]:
        raise ValueError("Frozen selector differs")
    definitions=N.load(QUESTIONS)
    sources=N.load(SOURCES/"sources.json")
    docs={}
    for source in sources:
        p=SOURCES/source["project"]/source["file"]
        if N.sha(p)!=source["sha256"] or source["commit"] not in source["url"]:
            raise ValueError("Pinned source differs")
        docs[source["project"]]=(p.name,p.read_text())
    tasks=[]
    for q in definitions:
        name,text=docs[q["project"]]
        tasks.append({"id":q["id"],"source_project":q["project"],"main":name,"category":q["category"],
                      "question":q["question"],"accepted":[q["answer"]],"new":q["answer"],"mode":"free",
                      "files":{name:text},"support":[a[0] for a in q["facts"]],
                      "fact_lines":annotations(text,q["facts"])})
    out.mkdir(parents=True,exist_ok=False)
    hashes=dict(ref["source_hashes"])
    for path in (Path(__file__),Path(reread_cost.__file__),QUESTIONS,DESIGN,SOURCES/"sources.json"):
        hashes[str(path.resolve().relative_to(ROOT))]=N.sha(path)
    for key,digest in hashes.items():
        if N.sha(ROOT/key)!=digest:
            raise ValueError("Source changed: "+key)
        target=out/"code_snapshot"/key
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/key).read_bytes())
    profiles=[]
    for model in design["models"]:
        for repeat in (1,2):
            profiles.append((model,repeat,"continued",["coverage","cost"]))
        profiles.append((model,1,"free",["coverage","cost"]))
    profiles.append((design["models"][0],1,"continued",["merged"]))
    cells=[]
    for model,repeat,history,arms in profiles:
        for i,t in enumerate(tasks):
            name=t["main"]
            reads=[] if history=="free" else [[name,None,None],[name,1,24],[name,1,8]]
            task={**t,"reads":reads}
            for arm in (arms if (i+repeat)%2 else arms[::-1]):
                key="/".join((model,str(repeat),history,t["id"],arm))
                cells.append(key)
                folder=out/key
                folder.mkdir(parents=True)
                (folder/"code_snapshot").symlink_to(out/"code_snapshot",target_is_directory=True)
                N.save(folder/"tasks.json",[task])
                N.save(folder/"protocol.json",{**ref,"model":model,"source_hashes":hashes,
                    "tasks_sha256":N.sha(folder/"tasks.json"),"max_requests":8,"budget_guard":200000,
                    "arms":{arm:arm},"trials":[{"project":0,"arm":arm}],
                    "scope":"Public single-document tasks. Only the prescribed old read actions, when present, "
                            "are unbilled; all eight possible post-history model actions count."})
    Random(24112026).shuffle(cells)
    N.save(out/"plan.json",{"cells":cells,"questions":definitions,"source_manifest":sources,
        "primary":"continued; cost minus coverage; both models and two repetitions; lower marked rereads and "
                  "total tokens at maintained exact correctness. Pooled token totals and per-project paired effects.",
        "secondary":"Unseeded search, one repetition per model. A merge-only anchor on the primary model once.",
        "budget":"Both selectors see identical candidates and use at most 2400 UTF-8 bytes of older text. "
                 "Latest read unchanged. Both share the same deterministic decomposition, first topical choice, "
                 "source attribution and repeated-line removal. Cost uses an observed-line literal-search proxy.",
        "scoring":"Case-sensitive flags, commands and variables. Yes/no ignores case. Marked reread counts a "
                  "retrieval returning a complete annotated original span from a fact previously visible, then "
                  "missing at request time. Unmeasurable terminal actions are reported.",
        "models":design["models"],"seed":24112026})


def preflight(out):
    rows=[]
    plan=N.load(out/"plan.json")
    with TemporaryDirectory() as temp:
        for history in ("continued","free"):
            for q in plan["questions"]:
                task_id=q["id"]
                folder=out/plan["models"][0]/"1"/history/task_id
                context={}
                for arm in ("coverage","cost"):
                    _,(t,)=pilot.load_frozen(folder/arm)
                    def chat(messages,tools):
                        context[arm]=partial.wire_messages(messages)
                        action=partial.action(dict(action="answer",text="offline",path=None,range=None),1)
                        return pilot.LLMResponse("",[action],usage=pilot.TokenUsage(0,0,0))
                    _,(rec,)=run_trial(t,arm,Path(temp)/history/task_id/arm,chat)
                    if rec["budget_active"]!=(history=="continued"):
                        raise ValueError("Unexpected initial activation: "+task_id)
                    if rec["budget_active"] and rec["older_output_bytes"]>reread_cost.BUDGET:
                        raise ValueError("Over budget")
                    rows.append({"history":history,"id":task_id,"arm":arm,"bytes":rec.get("older_output_bytes",0),
                                 "visible_native":rec["native_hash"],"sent_hash":rec["sent_hash"]})
                pair=rows[-2:]
                if pair[0]["visible_native"]!=pair[1]["visible_native"] or context["cost"][-1]!=context["coverage"][-1]:
                    raise ValueError("Underlying evidence or last message differs")
                if history=="free" and context["coverage"]!=context["cost"]:
                    raise ValueError("Nonidentical empty-history requests")
    N.save(out/"preflight.json",rows)
    print("Validated 48 native starting states; no model calls",flush=True)


def summarize(out):
    plan=N.load(out/"plan.json")
    groups=defaultdict(Counter)
    rows=[]
    for key in plan["cells"]:
        folder=out/key
        model,rep,history,task_id,arm=key.split("/")
        audit=N.load(folder/"audit.json")
        uses=N.load(folder/"usage.json")
        row,=N.load(folder/"summary.json")["trials"]
        if audit["status"]!="passed" or not uses["accounting_complete"] or uses["responses"]!=row["requests"]:
            raise ValueError("Incomplete ledger: "+key)
        if row["tokens"]["total_tokens"]!=uses["reported_total_tokens"]:
            raise ValueError("Usage totals disagree")
        rows.append({"model":model,"repeat":int(rep),"history":history,"id":task_id,**row})
        groups["/".join((model,history,arm))].update(runs=1,correct=row["correct"],requests=row["requests"],
            tokens=row["tokens"]["total_tokens"],retrievals=row["retrievals"],evidence_rereads=row["evidence_rereads"],
            any_hidden_rereads=row["any_hidden_rereads"],initial_missing=len(row["initial_missing"]),
            activated=row["activated"],terminal_unmeasured=row["terminal_unmeasured"])
    N.save(out/"comparison.json",{"groups":groups,"rows":rows})
    for k,v in groups.items():print(k,dict(v))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","preflight","cell","live","compare"))
    parser.add_argument("out",type=Path)
    parser.add_argument("subset",nargs="?")
    args=parser.parse_args()
    out=args.out.resolve()
    if args.action=="prepare":
        prepare(out)
    elif args.action=="preflight":
        preflight(out)
    elif args.action=="cell":
        cell(out/args.subset)
    elif args.action=="live":
        keys=[k for k in N.load(out/"plan.json")["cells"] if args.subset is None or k.startswith(args.subset+"/")]
        if not keys:
            raise ValueError("Unknown subset")
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(cell,[out/k for k in keys]))
    else:
        summarize(out)
