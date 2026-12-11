"""Compare scoped paragraph ranking, plain paragraph ranking and Concord."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import benefit_eval, benefit_tree_eval, ownership_eval, partial, pilot, section_rank, structure_analysis


ARMS = ("stock", "simplified", "section_rank")
ROOT = benefit_eval.ROOT
NATIVE = pilot.native
QUESTIONS = Path(__file__).with_name("section_rank_questions.json")
SOURCES = {
    "cargo": ROOT / "runs/concord-real-ownership-20261111-sources",
    "actions": ROOT / "runs/concord-real-structure-20261111-sources",
    "kubernetes": ROOT / "runs/concord-real-structure-20261111-sources",
}


def run_trial(task, arm, root, chat):
    with patch.object(benefit_eval.simplified, "Projection", section_rank.Projection):
        return benefit_eval.run_trial(task, arm, root, chat)


def score(task, arm, result, records, usage):
    row = benefit_eval.score(task, arm, result, records, usage)
    row["section_pair_requests"] = sum(record.get("section_pairs", 0) > 0 for record in records)
    return row


def preflight(tasks):
    diagnostics = []
    with TemporaryDirectory(prefix="concord-section-rank-") as directory:
        for task in tasks:
            inputs, stats = {}, {}
            locations = structure_analysis.evidence_locations(task)
            for arm in ARMS:
                captured = []

                def chat(messages, _tools):
                    captured.append(partial.wire_messages(messages))
                    call = partial.action({"action": "answer", "path": None, "text": "offline", "range": None}, 1)
                    return pilot.LLMResponse("", [call], usage=pilot.TokenUsage(0, 0, 0))

                result, (record,) = run_trial(task, arm, Path(directory) / f"{task['id']}--{arm}", chat)
                wire, = captured
                if result.final_answer != "offline" or record.get("charged_bytes", 0) > benefit_eval.simplified.BUDGET:
                    raise ValueError("Offline request failed: " + task["id"])
                inputs[arm] = wire
                latest = next(msg for msg in reversed(wire) if msg["content"].startswith(structure_analysis.TOOL_RESULT))
                stats[arm] = {
                    "native_hash": record["native_hash"], "latest_hash": pilot.digest(latest["content"]),
                    "input_bytes": len(pilot.canonical(wire)), "bindings": record["bindings"],
                    "projected": record["changed_projection"], "section_pairs": record.get("section_pairs", 0),
                    "missing_markers": structure_analysis.visible_support(wire, task, locations)["missing_markers"],
                }
                if arm != "stock":
                    edited = set(record.get("edited_older_reads", ()))
                    if any(before != after for index, (before, after) in enumerate(zip(inputs["stock"], wire, strict=True))
                           if index not in edited):
                        raise ValueError("Changed messages outside old evidence: " + task["id"])

            if stats["stock"]["missing_markers"] or any(
                len({arm[key] for arm in stats.values()}) != 1 for key in ("native_hash", "latest_hash")
            ):
                raise ValueError("Seeded tool evidence differs: " + task["id"])
            if not stats["section_rank"]["bindings"] and inputs["section_rank"] != inputs["simplified"]:
                raise ValueError("Unscoped input differs from the flat ranker: " + task["id"])
            diagnostics.append({"id": task["id"], "category": task["category"], "arms": stats,
                                "section_rank_changes_input": inputs["section_rank"] != inputs["simplified"]})
    return diagnostics


def prepare(output):
    reference, prior_tasks = pilot.load_frozen(benefit_tree_eval.REFERENCE)
    config = pilot.load_config()
    config.require_model()
    if (config.model, config.base_url) != (reference["model"], reference["base_url"]):
        raise ValueError("Model or endpoint differs from the verified comparison")

    tasks, sources = [], {}
    for question in NATIVE.load(QUESTIONS):
        project = question["source_project"]
        source_root = SOURCES[project]
        manifest = {entry["file"]: entry for entry in NATIVE.load(source_root / "sources.json")
                    if entry["project"] == project}
        files = {}
        for name, _, _ in question["reads"]:
            source = source_root / project / name
            if NATIVE.sha(source) != manifest[name]["sha256"]:
                raise ValueError("Pinned public document changed: " + str(source))
            files[name] = source.read_text(encoding="utf-8")
            sources[project, name] = manifest[name]
        tasks.append({**question, "files": files, "mode": "free", "accepted": [question["new"]]})

    # Keep input order identical to the canonical tasks used in the paid run.
    for task in tasks:
        task["files"] = dict(sorted(task["files"].items()))
    diagnostics = preflight(tasks)
    prior_diagnostics = preflight(prior_tasks)

    code = dict(reference["source_hashes"])
    for source in (Path(__file__), Path(section_rank.__file__), Path(benefit_tree_eval.__file__),
                   Path(benefit_tree_eval.tree_simplified.__file__), QUESTIONS):
        code[str(source.resolve().relative_to(ROOT))] = NATIVE.sha(source)
    output.mkdir(parents=True, exist_ok=False)
    NATIVE.save(output / "tasks.json", tasks)
    NATIVE.save(output / "sources.json", list(sources.values()))
    for name, expected in code.items():
        source = ROOT / name
        if NATIVE.sha(source) != expected:
            raise ValueError("Experiment code changed: " + name)
        snapshot = output / "code_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    trials = [{"project": index, "arm": ARMS[(index + offset) % len(ARMS)]}
              for index in range(len(tasks)) for offset in range(len(ARMS))]
    NATIVE.save(output / "protocol.json", {
        **reference, "source_hashes": code, "trials": trials, "tasks_sha256": NATIVE.sha(output / "tasks.json"),
        "max_requests": len(trials) * ownership_eval.MAX_EVENTS, "budget_guard": 500_000,
        "arms": {"stock": "Unmodified Concord observation projection",
                 "simplified": "Internal paragraph rank control",
                 "section_rank": "Same paragraph ranking with observed named sibling preference and its heading"},
        "scope": "Three held-out pairs targeting explicitly named sibling sections in authentic pinned documentation, "
                 "one ordinary long-history and one short-history control. The three arms share the two initial native "
                 "reads per question. One live repetition, with subsequent free reads and a common event limit.",
    })
    NATIVE.save(output / "offline-preflight.json", {"new_cases": diagnostics, "archived_regression": prior_diagnostics,
                                                    "new_model_requests": 0})
    print(f"Frozen {len(tasks)} questions, {len(trials)} live trajectories; checked {len(prior_tasks)} archived questions",
          flush=True)


def compare(output):
    _, tasks = pilot.load_frozen(output)
    if NATIVE.load(output / "audit.json")["status"] != "passed":
        raise ValueError("Live results must pass replay before comparison")
    rows = NATIVE.load(output / "summary.json")["trials"]
    by_trial = {(row["project"], row["arm"]): row for row in rows}
    pairs = [{"id": task["id"], "category": task["category"], "project": task["source_project"],
              "arms": {arm: by_trial[task["id"], arm] for arm in ARMS}} for task in tasks]

    def totals(cases):
        return {arm: {"tasks": len(cases), "correct": sum(row["arms"][arm]["correct"] for row in cases),
                      "total_tokens": sum(row["arms"][arm]["tokens"]["total_tokens"] for row in cases),
                      "followup_reads": sum(row["arms"][arm]["followup_reads"] for row in cases),
                      "section_pair_requests": sum(row["arms"][arm]["section_pair_requests"] for row in cases)}
                for arm in ARMS}

    NATIVE.save(output / "comparison.json", {
        "overall": totals(pairs), "pairs": pairs,
        "by_category": {category: totals([row for row in pairs if row["category"] == category])
                        for category in ("scope", "ordinary", "control")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
        if args.command == "audit":
            compare(output)
