"""Evaluate Concord's simplified projection on identical, frozen read histories."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import ownership_eval, partial, partial_sections, pilot, simplified, structure_analysis


ROOT = ownership_eval.ROOT
ARMS = ("stock", "simplified")
PROJECTS = ("nextjs", "typescript", "redis")
SOURCES = ROOT / "runs/concord-benefit-20261111-sources"
REFERENCE = ROOT / "runs/concord-list-units-20261111-seeded-v1"
BASE_SCORE = pilot.score


def run_trial(task, arm, root, chat):
    reads = []
    for index, (path, start, end) in enumerate(task["reads"]):
        span = None if start is None else {"start_line": start, "end_line": end}
        reads.append(partial.action({"action": "read_file", "path": path, "text": None, "range": span}, -index))
    seed = iter(reads)

    def seeded_chat(messages, tools):
        call = next(seed, None)
        if call is not None:
            return pilot.LLMResponse("", [call], usage=pilot.TokenUsage(0, 0, 0))
        return chat(messages, tools)

    with patch.object(partial_sections, "Projection", simplified.Projection), patch.object(
        ownership_eval, "MAX_EVENTS", ownership_eval.MAX_EVENTS + len(reads)
    ):
        result, records = ownership_eval.run_trial(task, arm, root, seeded_chat)
    for event, call, (path, start, end) in zip(result.events[:len(reads)], reads, task["reads"], strict=True):
        content = task["files"][path]
        expected = content if start is None else "".join(content.splitlines(keepends=True)[start - 1:end])
        actual, = event.tool_calls
        if (actual.tool_name, actual.tool_args, actual.tool_result) != (call.name, call.arguments, expected):
            raise ValueError("Seeded tool response differs from frozen source: " + task["id"])
    if len(records) <= len(reads):
        raise ValueError("The seeded history never reached the model: " + task["id"])
    result.llm_call_count -= len(reads)
    del result.events[:len(reads)]
    return result, records[len(reads):]


def normalize(value):
    return "|".join(field.strip().strip("\"'`").strip().casefold() for field in value.split("|"))


def score(task, arm, result, records, usage):
    row = BASE_SCORE({**task, "old": task["new"]}, arm, result, records, usage)
    row.update(category=task["category"], source_project=task["source_project"],
               correct=normalize(row["answer"]) in {normalize(value) for value in task["accepted"]},
               followup_reads=sum(row["actions"].get(name, 0) for name in ("grep", "read_file")),
               first_request_projected=records[0]["changed_projection"],
               saved_request_bytes=sum(record.get("saved_request_bytes", 0) for record in records))
    return row


def preflight(tasks):
    diagnostics = []
    with TemporaryDirectory(prefix="concord-benefit-preflight-") as directory:
        for task in tasks:
            pair = {}
            locations = structure_analysis.evidence_locations(task)
            for arm in ARMS:
                paid_wires = []

                def chat(messages, tools):
                    paid_wires.append(partial.wire_messages(messages))
                    answer = partial.action({"action": "answer", "path": None, "text": "offline", "range": None}, 1)
                    return pilot.LLMResponse("", [answer], usage=pilot.TokenUsage(0, 0, 0))

                result, records = run_trial(task, arm, Path(directory) / f"{task['id']}--{arm}", chat)
                if result.final_answer != "offline" or len(paid_wires) != 1 or len(records) != 1:
                    raise ValueError("Preflight failed: " + task["id"])
                record, = records
                wire, = paid_wires
                latest = next(message["content"] for message in reversed(wire) if message["content"].startswith(
                    structure_analysis.TOOL_RESULT))
                pair[arm] = {"native_hash": record["native_hash"], "latest_hash": pilot.digest(latest),
                             "projected": record["changed_projection"],
                             "input_bytes": len(pilot.canonical(wire)),
                             "missing_markers": structure_analysis.visible_support(wire, task, locations)["missing_markers"]}
            if any(pair["stock"][key] != pair["simplified"][key] for key in ("native_hash", "latest_hash")):
                raise ValueError("The two variants received different reads: " + task["id"])
            if pair["stock"]["missing_markers"]:
                raise ValueError("Shared history lacks a required marker: " + task["id"])
            if task["category"] == "control" and pair["stock"] != pair["simplified"]:
                raise ValueError("A short history should produce identical prompts: " + task["id"])
            diagnostics.append({"id": task["id"], "category": task["category"],
                                "old_only_markers": task["old_only_markers"], "arms": pair})
    return diagnostics


def prepare(output):
    native = pilot.native
    config = pilot.load_config()
    config.require_model()
    official = native.verify_official()
    manifest = native.load(SOURCES / "sources.json")
    documents = {project: {} for project in PROJECTS}
    for entry in manifest:
        source = SOURCES / entry["project"] / entry["file"]
        if native.sha(source) != entry["sha256"]:
            raise ValueError("Archived source changed: " + str(source))
        documents[entry["project"]][entry["file"]] = source.read_text(encoding="utf-8")

    by_project, question_files = {}, []
    for project in PROJECTS:
        path = Path(__file__).with_name(f"benefit_{project}.json")
        question_files.append(path)
        questions = native.load(path)
        if Counter(q["category"] for q in questions) != {"core": 4, "adjacent": 1, "control": 1}:
            raise ValueError("Expected four core, one adjacent and one control question per project")
        files = documents[project]
        prepared = []
        for question in questions:
            if question["source_project"] != project or normalize(question["new"]) not in {
                normalize(value) for value in question["accepted"]
            }:
                raise ValueError("Invalid scoring labels: " + question["id"])
            if question["category"] == "core" and (len(question["reads"]) != 2 or
                len({entry[0] for entry in question["reads"]}) != 2 or
                any(start is not None or end is not None for _, start, end in question["reads"])):
                raise ValueError("Core questions must start with two distinct full-document reads: " + question["id"])
            slices = []
            for name, start, end in question["reads"]:
                text = files[name]
                if start is None and end is None:
                    slices.append(text)
                    continue
                lines = text.splitlines(keepends=True)
                if not 1 <= start <= end <= len(lines):
                    raise ValueError("Invalid seeded line range: " + question["id"])
                slices.append("".join(lines[start - 1:end]))
            old_bytes = sum(len(text.encode()) for text in slices[:-1])
            if question["category"] in {"core", "adjacent"} and old_bytes <= simplified.BUDGET:
                raise ValueError("Expected a large prior read history: " + question["id"])
            old_only = [marker for marker in question["support"] if marker not in slices[-1]]
            latest_only = [marker for marker in question["support"] if marker in slices[-1]
                           and not any(marker in text for text in slices[:-1])]
            prepared.append({**question, "mode": "free", "files": files, "old_only_markers": old_only,
                             "latest_only_markers": latest_only})
        if sum(bool(q["old_only_markers"] and q["latest_only_markers"]) for q in prepared
               if q["category"] == "core") < 2:
            raise ValueError("Each project needs at least two core cases with evidence in both reads: " + project)
        by_project[project] = prepared
    tasks = [by_project[project][index] for index in range(6) for project in PROJECTS]
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique")
    diagnostics = preflight(tasks)

    code = dict(native.load(REFERENCE / "protocol.json")["source_hashes"])
    for source in (Path(__file__).resolve(), Path(simplified.__file__), *question_files):
        code[str(source.relative_to(ROOT))] = native.sha(source)
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "tasks.json", tasks)
    native.save(output / "sources.json", manifest)
    for name, checksum in code.items():
        data = (ROOT / name).read_bytes()
        if pilot.sha256(data).hexdigest() != checksum:
            raise ValueError("Frozen experiment code changed: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    trials = [{"project": index, "arm": arm} for index in range(len(tasks))
              for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]
    native.save(output / "protocol.json", {
        "official": official, "model": config.model, "base_url": config.base_url,
        "source_hashes": code, "tasks_sha256": native.sha(output / "tasks.json"), "trials": trials,
        "budget_guard": 1_200_000, "max_requests": len(trials) * ownership_eval.MAX_EVENTS,
        "arms": {"stock": "Unmodified Concord observation projection", "simplified": "Frozen path-ranked older evidence"},
        "scope": "12 paired whole-document questions, 3 accumulated excerpt questions and 3 short controls from new "
                 "public projects. Authored read history is identical within a pair. The model chooses its next action "
                 "with the same eight-event limit. Fixed source versions, with CRLF read as LF in both arms. "
                 "One live repetition per question and arm.",
        "accounting": "Seed actions invoke actual local tools without model calls. Their visible evidence counts in the "
                      "first live request. Report exact-answer accuracy, all post-seed calls and tokens, follow-up reads, "
                      "and whether the first prompt was compacted. Do not estimate free-search activation frequency.",
    })
    native.save(output / "offline-preflight.json", {"cases": diagnostics, "new_model_requests": 0})
    print(f"Frozen {len(tasks)} questions and {len(trials)} trajectories", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "live", "audit"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    else:
        with patch.multiple(pilot, ARMS=ARMS, SCHEMA=partial.SCHEMA, action=partial.action,
                            serialized_messages=partial.wire_messages, run_trial=run_trial, score=score):
            pilot.run(output, replay=args.command == "audit")
