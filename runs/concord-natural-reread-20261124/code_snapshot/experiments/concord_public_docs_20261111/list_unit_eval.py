"""Measure narrow list-item completion on new public documentation."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import list_units, ownership_eval, partial, partial_sections, pilot, structure_analysis


ROOT = ownership_eval.ROOT
ARMS = ("stock", "list_unit")
PROJECTS = ("poetry", "node", "prometheus")
SOURCES = ROOT / "runs/concord-list-units-20261111-sources"
REFERENCE = ROOT / "runs/concord-real-structure-20261111-combined-v1"
PARAGRAPH_PROJECTION = partial_sections.Projection
STOCK_SCORE = pilot.score


def run_trial(task, arm, root, chat):
    projection = PARAGRAPH_PROJECTION if arm == "grouped" else list_units.Projection
    with patch.object(partial_sections, "Projection", projection):
        return ownership_eval.run_trial(task, arm, root, chat)


def score(task, arm, result, records, usage):
    row = STOCK_SCORE({**task, "old": task["new"]}, arm, result, records, usage)
    answer = row["answer"].strip("`\"'").strip()
    row.update(category=task["category"], source_project=task["source_project"],
               correct=answer in task["accepted"], known_wrong_answer=answer in task["distractors"],
               list_items_completed=sum(record["list_items_completed"] for record in records),
               added_body_bytes=sum(record["added_body_bytes"] for record in records))
    return row


def probes(tasks):
    results = []
    with TemporaryDirectory(prefix="concord-list-unit-probe-") as directory:
        for task in tasks:
            if "probe" not in task:
                continue
            source, start, end = task["probe"]
            for arm in (*ARMS, "grouped"):
                actions = iter((
                    {"action": "read_file", "path": source, "text": None,
                     "range": {"start_line": start, "end_line": end}},
                    {"action": "answer", "path": None, "text": "offline", "range": None},
                ))
                wire = []

                def chat(messages, tools):
                    wire.append(partial.wire_messages(messages))
                    return pilot.LLMResponse("", [partial.action(next(actions), len(wire))],
                                             usage=pilot.TokenUsage(0, 0, 0))

                result, records = run_trial(task, arm, Path(directory) / f"{task['id']}--{arm}", chat)
                if result.final_answer != "offline" or len(records) != 2:
                    raise ValueError("Offline clipped-read probe did not run")
                support = structure_analysis.visible_support(wire[-1], task, structure_analysis.evidence_locations(task))
                if arm == "stock" and len(support["missing_markers"]) != 1:
                    raise ValueError("Probe must omit exactly one frozen evidence marker: " + task["id"])
                results.append({"id": task["id"], "arm": arm, "probe": task["probe"], **support,
                                "added_body_bytes": records[-1].get("added_body_bytes", 0),
                                "completed_list_items": records[-1].get("list_items_completed", 0)})
    return results


def parser_identity():
    path = which(list_units.PANDOC_ARGS[0])
    if path is None:
        raise ValueError("Pandoc with CommonMark source positions is required")
    binary = Path(path).resolve()
    return {"executable": binary.name, "sha256": pilot.native.sha(binary), "arguments": list(list_units.PANDOC_ARGS[1:])}


def prepare(output):
    native = pilot.native
    config = pilot.load_config()
    config.require_model()
    official = native.verify_official()
    parser = parser_identity()
    manifest = native.load(SOURCES / "sources.json")
    documents = {project: {} for project in PROJECTS}
    for entry in manifest:
        project, filename = entry["project"], entry["file"]
        source = SOURCES / project / filename
        if native.sha(source) != entry["sha256"]:
            raise ValueError("Archived source changed: " + str(source))
        text = source.read_bytes().decode("utf-8")
        if "\r" in text:
            raise ValueError("Expected LF line endings: " + str(source))
        documents[project][filename] = text

    tasks, question_files = [], []
    for project in PROJECTS:
        path = Path(__file__).with_name(f"list_unit_{project}.json")
        question_files.append(path)
        questions = native.load(path)
        if Counter(q["category"] for q in questions) != {"list_rule": 4, "lookup": 2}:
            raise ValueError("Expected four list cases and two controls: " + project)
        for q in questions:
            if q["source_project"] != project or q["new"] not in q["accepted"] or set(q["accepted"]) & set(q["distractors"]):
                raise ValueError("Invalid frozen question metadata: " + q["id"])
            files = documents[project]
            snippets = []
            for name, start, end in q["reads"]:
                lines = files[name].splitlines(keepends=True)
                if not 1 <= start <= end <= len(lines):
                    raise ValueError("Invalid support range: " + q["id"])
                snippets.append("".join(lines[start-1:end]))
            if not q["support"] or not all(any(marker in snippet for snippet in snippets) for marker in q["support"]):
                raise ValueError("Evidence markers missing from support ranges: " + q["id"])
            if ("probe" in q) != (q["category"] == "list_rule"):
                raise ValueError("Only list questions have a probe: " + q["id"])
            tasks.append({**q, "files": files, "mode": "free"})
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Question IDs must be unique")

    code = native.load(REFERENCE / "protocol.json")["source_hashes"]
    for source in (Path(__file__).resolve(), Path(list_units.__file__), *question_files):
        code[str(source.relative_to(ROOT))] = native.sha(source)
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "tasks.json", tasks)
    native.save(output / "sources.json", manifest)
    for name, checksum in code.items():
        payload = (ROOT / name).read_bytes()
        if pilot.sha256(payload).hexdigest() != checksum:
            raise ValueError("Frozen code changed: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(payload)
    trials = [{"project": i, "arm": arm} for i in range(len(tasks))
              for arm in (ARMS if i % 2 == 0 else ARMS[::-1])]
    native.save(output / "protocol.json", {
        "official": official, "model": config.model, "base_url": config.base_url,
        "source_hashes": code, "tasks_sha256": native.sha(output / "tasks.json"), "parser": parser,
        "budget_guard": 1_900_000, "max_requests": len(trials) * ownership_eval.MAX_EVENTS, "trials": trials,
        "arms": {"stock": "Concord with path and line numbers",
                 "list_unit": "Same presentation, completing only intersected leaf Markdown list items when clipped"},
        "scope": "Poetry, Node.js and Prometheus only. Four list tasks and two lookup controls per project. "
                 "Free search from first request, frozen files, eight events, one run per cell.",
        "probe": "Twelve hand-selected short slices on these same held-out sources. The common reads deliberately omit "
                 "one key marker each; compare stock, old paragraph completion and list-item completion offline.",
        "scoring": "Exact accepted values after casefolding and trimming quotes. Compare total correctness, model requests, "
                   "search/read actions and total tokens. Inspect actual retrieval actions and evidence visibility.",
        "algorithm_budget": "384 additional body bytes per tool result, matching the earlier paragraph budget. "
                            "No question, answer, filename keywords or scoring markers are used by the projection.",
    })
    diagnostics = probes(tasks)
    native.save(output / "offline-probes.json", {"probes": diagnostics, "new_model_requests": 0})
    print(f"Frozen {len(tasks)} questions and {len(trials)} trajectories; checked {len(diagnostics)} offline slices", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("prepare", "live", "audit"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
        return
    if parser_identity() != pilot.native.load(output / "protocol.json")["parser"]:
        raise ValueError("Pandoc changed since preparation")
    with patch.multiple(pilot, ARMS=ARMS, SCHEMA=partial.SCHEMA, action=partial.action,
                        serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
        pilot.run(output, replay=args.command == "audit")


if __name__ == "__main__":
    main()
