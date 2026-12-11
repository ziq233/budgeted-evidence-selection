"""Compare evidence projection on identical archived tool actions, without model calls."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse

from . import benefit_eval, generalization_eval, partial, partial_sections, pilot, section_rank, structure_analysis


ROOT = benefit_eval.ROOT / "runs"
NATIVE = pilot.native
FREE_RUNS = ("concord-generalization-20261113-v1", "concord-generalization-20261113-repeat-2",
             "concord-generalization-20261113-repeat-3")
SEEDED_RUN = "concord-section-rank-20261111-v1"
ARMS = ("stock", "section_rank", "contained", "merged")


class ContainedProjection(pilot.Projection):
    """Reduce repeated ranges using the identity of valid source blocks."""

    def __init__(self, arm, task, revision, workspace):
        super().__init__("stock", task, revision, workspace)
        self.merge = arm == "merged"

    def __call__(self, messages, **kwargs):
        sent = super().__call__(messages, **kwargs)
        runtime, evidence = kwargs["runtime"], kwargs["tool_evidence"]
        reads = []
        for index, message in enumerate(sent):
            if message["role"] == "tool":
                blocks = [runtime.get_block(key) for key in evidence.get(message["tool_call_id"], ())]
                valid = [block for block in blocks if block.is_valid()]
                if valid:
                    reads.append((index, valid))

        old = reads[:-1]
        self.records[-1].update(
            read_messages=len(reads),
            older_source_count=len({ref.object_id for _, blocks in old for block in blocks for ref in block.source_set}),
            older_input_bytes=sum(len(block.content.encode()) for _, blocks in old for block in blocks),
        )
        if not old:
            return sent
        if self.merge:
            return self.merge_overlaps(sent, old, reads[-1][1])

        later = defaultdict(list)
        dropped = 0
        for index, blocks in reversed(reads):
            shown = []
            for block in blocks:
                ref, = block.source_set
                start, end = ref.span.start_line, ref.span.end_line
                key = ref.object_id, ref.version
                duplicates = ["".join(lines[start - lower:end - lower + 1])
                              for lower, upper, lines in later[key] if lower <= start <= end <= upper]
                if any(content != block.content for content in duplicates):
                    raise ValueError("Same source version and line range have different contents")
                if duplicates:
                    dropped += 1
                else:
                    shown.append((ref, block))
            if len(shown) != len(blocks):
                sent[index]["content"] = "\n".join(
                    f"{ref.object_id} [lines {ref.span.start_line}-{ref.span.end_line}]\n{block.content}"
                    for ref, block in shown)
            for ref, block in shown:
                later[ref.object_id, ref.version].append((ref.span.start_line, ref.span.end_line,
                                                         block.content.splitlines(keepends=True)))
        self.records[-1].update(changed_projection=bool(dropped), removed_excerpts=dropped)
        return sent

    def merge_overlaps(self, sent, old, latest):
        newest, older = defaultdict(list), defaultdict(list)
        for block in latest:
            ref, = block.source_set
            newest[ref.object_id, ref.version].append((ref.span.start_line, ref.span.end_line,
                                                       block.content.splitlines(keepends=True)))
        dropped = 0
        for index, blocks in old:
            for order, block in enumerate(blocks):
                ref, = block.source_set
                key = ref.object_id, ref.version
                start, end = ref.span.start_line, ref.span.end_line
                lines = block.content.splitlines(keepends=True)
                cover = [text[start - lower:end - lower + 1] for lower, upper, text in newest[key]
                         if lower <= start <= end <= upper]
                if cover:
                    if any(piece != lines for piece in cover):
                        raise ValueError("Overlapping valid source versions contain different text")
                    dropped += 1
                else:
                    older[key].append((start, end, (index, order), lines))

        rendered = defaultdict(list)
        for (source, _version), spans in older.items():
            merged = []
            for start, end, position, lines in sorted(spans):
                if not merged or start > merged[-1][1]:
                    merged.append((start, end, position, lines))
                    continue
                lower, upper, previous, text = merged[-1]
                overlap = min(upper, end) - start + 1
                if text[start - lower:start - lower + overlap] != lines[:overlap]:
                    raise ValueError("Overlapping valid source versions contain different text")
                merged[-1] = lower, max(upper, end), max(previous, position), text + lines[overlap:]
                dropped += 1
            for start, end, (index, order), lines in merged:
                rendered[index].append((order, f"{source} [lines {start}-{end}]\n" + "".join(lines)))
        if not dropped:
            return sent
        compact = [dict(message) for message in sent]
        for index, _ in old:
            compact[index]["content"] = "\n".join(text for _, text in sorted(rendered[index]))
        if len(pilot.canonical(compact)) >= len(pilot.canonical(sent)):
            return sent
        self.records[-1].update(changed_projection=True, removed_excerpts=dropped,
                                sent_hash=pilot.digest(pilot.canonical(compact).decode()))
        return compact


def replay(task, actions, arm, root, seeded):
    wires = []

    def chat(messages, tools):
        wires.append(partial.wire_messages(messages))
        index = len(wires)
        return pilot.LLMResponse("", [partial.action(actions[index - 1], index)], usage=pilot.TokenUsage(0, 0, 0))

    projection = ContainedProjection if arm in ("contained", "merged") else section_rank.Projection
    if seeded:
        with patch.object(benefit_eval.simplified, "Projection", projection):
            _, records = benefit_eval.run_trial(task, arm, root, chat)
    else:
        with patch.object(partial_sections, "Projection", projection):
            _, records = generalization_eval.ownership_eval.run_trial(task, arm, root, chat)
    if len(wires) != len(actions) or len(records) != len(actions):
        raise ValueError("Offline trace ended at a different step: " + task["id"])
    return wires, records


def measure(folder, task, trajectory, archive_arm, count, root, seeded):
    archived, actions = structure_analysis.read_trace(folder / "trials" / f"{task['id']}--{archive_arm}", count)
    results = {arm: replay(task, actions, arm, root / arm, seeded) for arm in ARMS}
    if results[archive_arm][0] != archived:
        raise ValueError("Original messages did not replay: " + str(folder) + " " + archive_arm)
    requests = []
    for index, action in enumerate(actions):
        stock, original = (sequence[index] for sequence in results["stock"])
        stock_size = len(pilot.canonical(stock))

        def observed(wire):
            return [row["content"] for row in wire if row["role"] == "user" and
                    row["content"].startswith(structure_analysis.TOOL_RESULT)]

        evidence = observed(stock)
        visible = [marker for marker in task["support"] if any(marker in excerpt for excerpt in evidence)]
        arms = {}
        for arm in ARMS[1:]:
            projected, record = (sequence[index] for sequence in results[arm])
            new_evidence = observed(projected)
            if (record["native_hash"] != original["native_hash"] or len(new_evidence) != len(evidence) or
                (new_evidence and new_evidence[-1] != evidence[-1])):
                raise ValueError("Policy changed the underlying read history: " + task["id"])
            if any(a != b and not a["content"].startswith(structure_analysis.TOOL_RESULT)
                   for a, b in zip(stock, projected, strict=True)):
                raise ValueError("Policy modified a non-evidence message: " + task["id"])
            lost = [marker for marker in visible if not any(marker in excerpt for excerpt in new_evidence)]
            if arm in ("contained", "merged") and lost:
                raise ValueError("Removing overlapping excerpts lost a visible reference excerpt: " + task["id"])
            arms[arm] = {"saved_bytes": stock_size - len(pilot.canonical(projected)),
                         "removed_excerpts": record.get("removed_excerpts", 0),
                         "lost_markers": lost, "bindings": record["bindings"]}
        metadata = results["contained"][1][index]
        requests.append({"request": index + 1, "action": action["action"], "stock_bytes": stock_size,
                         "older_input_bytes": metadata["older_input_bytes"], "older_sources": metadata["older_source_count"],
                         "read_messages": metadata["read_messages"], "visible_reference_markers": len(visible), "arms": arms})
    return {"task": task["id"], "project": task["source_project"], "archive_arm": archive_arm,
            "trajectory": trajectory, "requests": requests}


def load_trajectories():
    for name in FREE_RUNS:
        run = ROOT / name
        comparison = NATIVE.load(run / "comparison.json")
        for pair in comparison["pairs"]:
            folder = run / pair["project"] / pair["id"]
            _, (task,) = pilot.load_frozen(folder)
            for arm, row in pair["arms"].items():
                yield folder, task, name, arm, row["requests"], False
    run = ROOT / SEEDED_RUN
    _, tasks = pilot.load_frozen(run)
    for row in NATIVE.load(run / "summary.json")["trials"]:
        if row["arm"] in ARMS[:2]:
            task = next(task for task in tasks if task["id"] == row["project"])
            yield run, task, SEEDED_RUN, row["arm"], row["requests"], True


def summarize(trajectories):
    requests = [request for trajectory in trajectories for request in trajectory["requests"]]
    total = sum(request["stock_bytes"] for request in requests)
    variants = {}
    for arm in ARMS[1:]:
        variants[arm] = {"saved_request_bytes": sum(request["arms"][arm]["saved_bytes"] for request in requests),
                         "changed_requests": sum(request["arms"][arm]["saved_bytes"] > 0 for request in requests),
                         "requests_losing_markers": sum(bool(request["arms"][arm]["lost_markers"]) for request in requests),
                         "answer_requests_losing_markers": sum(request["action"] == "answer" and
                            bool(request["arms"][arm]["lost_markers"]) for request in requests),
                         "changed_trajectories": sum(any(request["arms"][arm]["saved_bytes"] > 0
                             for request in row["requests"]) for row in trajectories)}
    return {"trajectories": len(trajectories), "requests": len(requests), "stock_bytes": total, "arms": variants}


def run(output):
    by_cohort = defaultdict(list)
    with TemporaryDirectory(prefix="concord-projection-replay-") as directory:
        for index, (folder, task, name, arm, count, seeded) in enumerate(load_trajectories()):
            row = measure(folder, task, name, arm, count, Path(directory) / str(index), seeded)
            by_cohort["seeded" if seeded else "free"].append(row)
    overall = {cohort: summarize(rows) for cohort, rows in by_cohort.items()}
    with output.open("xb") as stream:
        stream.write(pilot.canonical({"new_model_requests": 0, "overall": overall, "trajectories": dict(by_cohort)}) + b"\n")
    print(overall, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
