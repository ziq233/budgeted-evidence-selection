"""Run matched closed-corpus decisions using a logged-in Codex CLI and frozen replay payloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from . import replay

MODEL = "gpt-6-astra"
MAX_LOOKUPS = 5
SEED = 20261202
INSTRUCTIONS = """You are helping a user resume a previous conversation about a project's documentation.
Answer for the current release, briefly, and cite the supporting file and inclusive line range(s).
Earlier chat text describes the previous session. Evidence attached to historical read calls is rendered by the conversation system.
Use your judgment whether to answer from the material in the conversation or consult the current workspace.
This is a closed-document task. Use only the actions described here; do not use native tools, the web or other files.
Emit one JSON action. answer: set answer and citations; cite ranges that actually support the answer.
grep: query is a nonempty case-insensitive literal substring; optional path; returns up to 8 hits with surrounding lines across all scoped files.
read_file: specify a known path and 1-based inclusive start and end, at most 80 lines.
glob: supply a filename pattern as query, '*' lists all scoped paths. Use empty strings/zeros/[] for unused fields.
You have at most five current-workspace lookups. A current lookup result includes a file name and inclusive line range above its contents."""
STR = {"type":"string"}
NUM = {"type":"integer"}
def obj(props):
    return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}
SCHEMA = obj({"action":{"type":"string","enum":["answer","glob","grep","read_file"]},
              "path":STR,"query":STR,"start":NUM,"end":NUM,"answer":STR,
              "citations":{"type":"array","items":obj({"path":STR,"start":NUM,"end":NUM})}})


def codex_decision(session, directory, idx, run):
    envelope = json.dumps(session, ensure_ascii=False, indent=2)
    prompt = INSTRUCTIONS + "\n\nConversation and current tool results follow as JSON.\n" + envelope
    dest = run / f"decision-{idx:02d}"
    dest.mkdir()
    (dest / "prompt.txt").write_text(prompt, encoding="utf-8")
    cmd = ["codex","exec","--ephemeral","--ignore-user-config","--skip-git-repo-check","--color","never","--json",
           "-C",str(directory),"-s","read-only","-m",MODEL,"-c",'model_reasoning_effort="low"',
           "-c",'web_search="disabled"', "--disable","apps","--disable","plugins","--disable","multi_agent",
           "--disable","shell_tool","--enable","skip_host_skill_discovery","--output-schema",str(run.parents[2]/"action-schema.json"),"-"]
    raw = subprocess.run(cmd,input=prompt,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=240)
    # Persist only receipt information and assistant-declared actions, never the user's client configuration.
    events = [json.loads(line) for line in raw.stdout.splitlines() if line.strip()]
    result = [x["item"] for x in events if x["type"]=="item.completed"]
    usage = [x["usage"] for x in events if x["type"]=="turn.completed"]
    messages = [item["text"] for item in result if item["type"]=="agent_message"]
    receipt = {"returncode":raw.returncode,"item_types":[item["type"] for item in result],
               "threads":[x["thread_id"] for x in events if x["type"]=="thread.started"],"usage":usage,
               "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
               "provider_errors":[x.get("message") for x in events if x["type"]=="error"]}
    replay.save(dest/"receipt.json",receipt)
    if raw.returncode or len(usage)!=1 or len(messages)!=1 or set(receipt["item_types"])-{"agent_message","reasoning","error"}:
        raise RuntimeError(f"Unexpected Codex receipt in {dest}: exit {raw.returncode} items {receipt['item_types']}")
    action = json.loads(messages[0])
    replay.save(dest/"action.json",action)
    return action, usage[0]


def run_pair_side(job):
    project, key, arm, replay_dir, out = job
    run = out/project/key/arm
    run.mkdir(parents=True, exist_ok=False)
    path = replay.CASES/project
    old_reply = next(c["old_answer"] for c in replay.read_json(path/"cases.json") if c["id"]==key)
    projected = replay.read_json(replay_dir/project/key/arm/"initial.json")
    convo = {"project":project, "prior_user_message":projected["question"],"prior_tool_history":projected["history"],
             "prior_assistant_answer":old_reply,
             "resumed_user_message":"I'm back. For the release we're using now: "+projected["question"],
             "current_turns":[]}
    usages, results, final = [], [], None
    with TemporaryDirectory() as workdir:
        for idx in range(MAX_LOOKUPS+1):
            action,usage = codex_decision(convo,Path(workdir),idx,run)
            usages.append(usage)
            name = action["action"]
            if name == "answer":
                final = action
                break
            if idx==MAX_LOOKUPS:
                break
            path_arg, query = action["path"] or None, action["query"] or None
            start,end = action["start"] or None,action["end"] or None
            if name=="read_file" and (start is None or end is None or not 1<=end-start+1<=80):
                raise ValueError(f"Invalid read in {run}: {start},{end}")
            if name=="glob" and not query:
                raise ValueError(f"Empty glob in {run}")
            item = replay.lookup(path,name,path_arg,query,start,end)
            replay.save(run/f"decision-{idx:02d}"/"tool.json",item)
            results.append(item)
            convo["current_turns"].append({"requested_action":action,"tool_result":item["content"]})
    audit = replay.read_json(replay_dir/project/key/arm/"audit.json")
    outcome = {"project":project,"id":key,"arm":arm,"answer":final,"complete":final is not None,
               "usage":{k:sum(u[k] for u in usages) for k in usages[0]},"model_decisions":len(usages),
               "lookup_score":replay.score_lookups(audit["initial_coverage"],results)}
    replay.save(run/"result.json",outcome)
    print(project,key,arm,"lookups",len(results),"completed",final is not None,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("replay",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    replay_dir,out=args.replay.resolve(),args.out.resolve()
    manifest=replay.read_json(replay_dir/"manifest.json")
    out.mkdir(parents=True,exist_ok=False)
    jobs=[(p,k,a,replay_dir,out) for p,k in manifest["cases"] for a in manifest["arms"]]
    random.Random(SEED).shuffle(jobs)
    replay.save(out/"action-schema.json",SCHEMA)
    replay.save(out/"plan.json",{"model":MODEL,"effort":"low","max_lookups":MAX_LOOKUPS,"order":[j[:3] for j in jobs],
                "seed":SEED,"cli_version":subprocess.check_output(["codex","--version"],text=True).strip(),
                "reader_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "replay_manifest_sha256":hashlib.sha256((replay_dir/"manifest.json").read_bytes()).hexdigest()})
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_pair_side,jobs))

if __name__=="__main__":
    main()
