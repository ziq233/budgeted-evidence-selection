"""Free-search replication on real documents selected by source structure."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import ownership_eval, partial, pilot


ROOT = ownership_eval.ROOT
ARMS = ownership_eval.ARMS
SOURCES = ROOT / "runs/concord-real-structure-20261111-sources"
REFERENCE = ROOT / "runs/concord-real-ownership-20261111-v1"
PROJECTS = ("actions", "kubernetes", "terraform")
CATEGORIES = ("object", "list_rule", "table_rule", "lookup")


def prepare(output):
    native = pilot.native
    config = pilot.load_config()
    config.require_model()
    official = native.verify_official()
    manifest = native.load(SOURCES / "sources.json")
    documents = {project: {} for project in PROJECTS}
    for entry in manifest:
        project, filename = entry["project"], entry["file"]
        source = SOURCES / project / filename
        if native.sha(source) != entry["sha256"]:
            raise ValueError("Source changed: " + str(source))
        text = source.read_bytes().decode("utf-8")
        if "\r" in text:
            raise ValueError("The runner expects LF line endings: " + str(source))
        documents[project][filename] = text

    tasks, question_files = [], []
    for project in PROJECTS:
        path = Path(__file__).with_name(f"structure_{project}.json")
        question_files.append(path)
        questions = native.load(path)
        if Counter(q["category"] for q in questions) != Counter(dict.fromkeys(CATEGORIES, 2)):
            raise ValueError("Expected two questions per category: " + project)
        for question in questions:
            if question["source_project"] != project:
                raise ValueError("Question belongs to an unexpected project: " + question["id"])
            if question["new"] not in question["accepted"] or set(question["accepted"]) & set(question["distractors"]):
                raise ValueError("Ambiguous score labels: " + question["id"])
            snippets = []
            files = documents[project]
            for path, start, end in question["reads"]:
                lines = files[path].splitlines(keepends=True)
                if not 1 <= start <= end <= len(lines):
                    raise ValueError("Invalid support range: " + question["id"])
                snippets.append("".join(lines[start - 1:end]))
            if not question["support"] or not all(any(marker in snippet for snippet in snippets)
                                                  for marker in question["support"]):
                raise ValueError("Support markers missing from source ranges: " + question["id"])
            tasks.append({**question, "files": files, "mode": "free"})
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Question IDs must be unique")

    # Exercise the exact runner on every input before the first paid request.
    with TemporaryDirectory(prefix="concord-structure-preflight-") as temporary:
        for task in tasks:
            for arm in ARMS:
                actions = iter((
                    {"action": "grep", "path": None, "text": task["support"][0].splitlines()[0], "range": None},
                    {"action": "answer", "path": None, "text": "offline preflight", "range": None},
                ))

                def chat(messages, tools):
                    return pilot.LLMResponse("", [partial.action(next(actions), len(messages))],
                                             usage=pilot.TokenUsage(0, 0, 0))

                result, records = ownership_eval.run_trial(task, arm, Path(temporary) / f"{task['id']}--{arm}", chat)
                if result.final_answer != "offline preflight" or len(records) != 2:
                    raise ValueError("Preflight failed: " + task["id"])

    code = native.load(REFERENCE / "protocol.json")["source_hashes"]
    for source in [Path(__file__).resolve(), Path(__file__).with_name("structure_analysis.py"), *question_files]:
        code[str(source.relative_to(ROOT))] = native.sha(source)
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "tasks.json", tasks)
    native.save(output / "sources.json", manifest)
    for name, checksum in code.items():
        payload = (ROOT / name).read_bytes()
        if pilot.sha256(payload).hexdigest() != checksum:
            raise ValueError("Frozen candidate or runner changed: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
    trials = [{"project": index, "arm": arm} for index in range(len(tasks))
              for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]
    native.save(output / "protocol.json", {
        "official": official, "model": config.model, "base_url": config.base_url,
        "source_hashes": code, "tasks_sha256": native.sha(output / "tasks.json"),
        "budget_guard": 1_600_000, "max_requests": len(trials) * ownership_eval.MAX_EVENTS, "trials": trials,
        "arms": {"stock": "Concord with path and line numbers", "grouped": "Frozen split-and-complete projection"},
        "scope": "Three previously unused projects, two questions per project in each of four document structures. "
                 "Both agents search freely with the same files and eight events. No source changes. One run per cell.",
        "scoring": "Match the frozen accepted values after casefolding and trimming outer quotes. Record wrong alternatives. "
                   "Count non-answers as incorrect, with all usage. Evidence markers and spans are for evaluation only.",
        "replication_criterion": "Before changing the algorithm, confirm the same evidence failure in at least two "
                                 "of these projects. Check actual tool text and replay relevant actions offline. "
                                 "The prior Compose example does not count as a new replication.",
    })
    print(f"Frozen {len(tasks)} questions and {len(trials)} preflighted trajectories", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "live", "audit"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with patch.multiple(pilot, ARMS=ARMS, SCHEMA=partial.SCHEMA, action=partial.action,
                        serialized_messages=partial.wire_messages, run_trial=ownership_eval.run_trial,
                        score=ownership_eval.score):
        if args.command == "prepare":
            prepare(args.output.resolve())
        else:
            pilot.run(args.output.resolve(), replay=args.command == "audit")


if __name__ == "__main__":
    main()
