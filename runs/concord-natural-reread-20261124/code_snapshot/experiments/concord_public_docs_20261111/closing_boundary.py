"""Check mixed questions that name one branch but need a second, unnamed branch."""

import argparse
from pathlib import Path

from . import closing_eval as base


CASES = [
    ("A", "fold-defaults", "fold-and-print", "For an mdBook audit, report the default level in "
     "`[output.html.fold]` and the name of the separate setting controlling page breaks between chapters "
     "of the printable book. Reply number|setting-name.", "0|page-break",
     ["Defaults to `0`.","**page-break:** Insert page breaks between chapters."]),
    ("A", "search-feature-pair", "share-and-complete", "I'm enabling Search sharing in Material for MkDocs. "
     "What theme feature flag enables it, and which arrow key accepts the proposed completion of the last "
     "word when typing in search? Reply flag|direction; give the direction as left, right, up or down.",
     "search.share|right", ["- search.share","accepted with the ++arrow-right++ key"]),
    ("B", "lock-url-strategies", "url-and-hashes", "The PDM lock guide's `Static URLs` section mentions how "
     "to turn that strategy off. What is its disabling strategy name, and what separate pdm lock option "
     "refreshes all file hashes without changing dependencies? Reply strategy-name|--option.",
     "no_static_urls|--refresh",["--strategy no_static_urls","pdm lock --refresh"]),
    ("B", "all-sort-direction", "all-and-collation", "In DuckDB's `ORDER BY ALL`, may ALL be followed by "
     "another sort expression? For ordinary text ordering, which character encoding's binary values does "
     "the default collation compare? Reply yes or no, then | and the encoding name with a hyphen.",
     "no|utf-8",["it must be by itself","binary UTF-8 values"]),
]


def prepare(out, parent):
    n = base.N
    out.mkdir(parents=True,exist_ok=False)
    source = Path(__file__).resolve()
    relative = str(source.relative_to(base.ROOT))
    first = parent/CASES[0][0]/"continued"/CASES[0][1]/"stock"
    reference, _ = base.pilot.load_frozen(first)
    hashes = {**reference["source_hashes"],relative:n.sha(source)}
    snapshot = out/"code_snapshot"
    for filename, expected in hashes.items():
        file = base.ROOT/filename
        if n.sha(file) != expected:
            raise ValueError("File changed: "+filename)
        target = snapshot/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(file.read_bytes())
    cells = []
    for index, (panel, template, name, question, answer, support) in enumerate(CASES):
        for history in ("free","continued"):
            protocol, (task,) = base.pilot.load_frozen(parent/panel/history/template/"stock")
            if not all(marker in task["files"][task["main"]] for marker in support):
                raise ValueError("Boundary reference missing: "+name)
            task = {**task,"id":name,"panel":"C","category":"named-and-implicit","question":question,
                    "support":support,"accepted":[answer],"new":answer}
            order = (index+int(history=="continued")) % len(base.ARMS)
            for arm in base.ARMS[order:]+base.ARMS[:order]:
                key = "/".join(("C",history,name,arm))
                cells.append(key)
                folder = out/key
                folder.mkdir(parents=True)
                (folder/"code_snapshot").symlink_to(snapshot,target_is_directory=True)
                n.save(folder/"tasks.json",[task])
                n.save(folder/"protocol.json",{**protocol,"source_hashes":hashes,
                    "tasks_sha256":n.sha(folder/"tasks.json"),"arms":{arm:arm},
                    "trials":[{"project":0,"arm":arm}]})
    n.save(out/"plan.json",{"cells":cells,"questions":len(CASES),"arms":base.ARMS,
        "selection":"Deliberate boundary probe after panels A/B. Four new questions on the same pinned "
                    "projects. Each question names one section explicitly but also needs an unnamed sibling. "
                    "Frozen together before this panel. Not an estimate of population frequency.",
        "primary_metrics":"Both answer fields correct, original support visible on the first paid request, "
                          "extra retrievals and actual tokens. Same frozen policies and budgets."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("parent",type=Path)
    args=p.parse_args()
    prepare(args.out.resolve(),args.parent.resolve())
