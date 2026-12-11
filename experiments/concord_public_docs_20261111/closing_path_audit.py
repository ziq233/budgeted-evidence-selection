"""Attribute prompt-size changes on the stock actions for each paid closing task."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse

from . import closing_eval as base, closing_handoff, structure_analysis


def evidence(wire):
    return [m["content"] for m in wire if m["role"] == "user"
            and m["content"].startswith(structure_analysis.TOOL_RESULT)]


def audit(out):
    groups, cases = {}, []
    with TemporaryDirectory(prefix="concord-fixed-actions-") as tmp:
        for key in base.N.load(out/"plan.json")["cells"]:
            panel, history, task_id, arm = key.split("/")
            if arm != "stock":
                continue
            folder = out/key
            _, (task,) = base.pilot.load_frozen(folder)
            row, = base.N.load(folder/"summary.json")["trials"]
            archive, actions = structure_analysis.read_trace(folder/"trials"/(task_id+"--stock"),row["requests"])
            for candidate in base.ARMS:
                method = closing_handoff.run_trial if history == "handoff" else base.run_trial
                with patch.object(base,"run_trial",method):
                    wires, records = base.replay_path(task,actions,candidate,Path(tmp)/key/candidate)
                if candidate == "stock" and wires != archive:
                    raise ValueError("Baseline request replay mismatch: "+key)
                metrics = Counter(cases=1)
                first_lost = []
                for i,(stock,wire,record) in enumerate(zip(archive,wires,records,strict=True)):
                    before, after = len(base.pilot.canonical(stock)),len(base.pilot.canonical(wire))
                    old, new = evidence(stock),evidence(wire)
                    changed_unrelated = any(a!=b for a,b in zip(stock,wire,strict=True)
                        if a["role"]!="user" or not a["content"].startswith(structure_analysis.TOOL_RESULT))
                    if old[-1:]!=new[-1:] or len(old)!=len(new) or changed_unrelated:
                        raise ValueError("Latest read or unrelated content changed")
                    lost = [marker for marker in task["support"] if any(marker in msg for msg in old)
                            and not any(marker in msg for msg in new)]
                    if candidate == "merged" and lost:
                        raise ValueError("Lossless merge removed a support marker")
                    metrics.update(requests=1, stock_bytes=before, sent_bytes=after, bytes_saved=before-after,
                                   lost_requests=bool(lost), changed=stock!=wire,
                                   tree=bool(record.get("bindings")), merge=bool(record.get("removed_excerpts")))
                    if i == 0:
                        first_lost = lost
                metrics.update(cases_losing_initial_support=bool(first_lost))
                groups.setdefault(history,{}).setdefault(candidate,Counter()).update(metrics)
                cases.append({"panel":panel,"history":history,"task":task_id,"arm":candidate,
                              "first_lost":first_lost,**metrics})
    base.N.save(out/"stock-path-audit.json",{"new_model_requests":0,"groups":groups,"cases":cases})
    for history,arms in groups.items():
        both=arms["both"]
        print(history,both["cases"],round(100*both["bytes_saved"]/both["stock_bytes"],2),
              both["cases_losing_initial_support"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    audit(p.parse_args().out.resolve())
