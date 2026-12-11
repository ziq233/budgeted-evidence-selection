"""Preserve the newest Concord read and rank already observed older evidence."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.concord_tree_generalization_20261106.selection import project

from . import markdown, ownership_eval, partial, partial_sections, pilot, structure_analysis


BUDGET = markdown.BUDGET
NOTICE = "[Selected earlier evidence. Other passages remain available through the tools.]\n"
RUNS = (
    "concord-tree-public-docs-20261111-v2",
    "concord-tree-public-docs-partial-20261111-v3",
    "concord-tree-public-docs-grouped-20261111-v1",
    "concord-real-ownership-20261111-v1",
    "concord-real-structure-20261111-combined-v1",
    "concord-list-units-20261111-v1",
)


@lru_cache(maxsize=16)
def source_nodes(source, content):
    spans = []
    start = 0
    for node in markdown.nodes(source, content):
        end = start + len(node["text"].splitlines())
        spans.append((node, start, end))
        start = end
    return spans


def observed_nodes(root, blocks_by_source):
    """Identify headings locally, but build candidates only from observed lines."""
    nodes = []
    for source_index, (source, blocks) in enumerate(sorted(blocks_by_source.items())):
        path = (root / source).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Evidence source is outside the workspace: " + source)
        content = path.read_text()
        version = pilot.digest(content)
        lines = content.splitlines(keepends=True)
        observed = set()
        for block in blocks:
            ref, = block.source_set
            start, end = ref.span.start_line - 1, ref.span.end_line
            if ref.version != version or "".join(lines[start:end]) != block.content:
                raise ValueError("Observed source version or range differs: " + source)
            observed.update(range(start, end))

        headings = {}
        for original, start, end in source_nodes(source, content):
            parent = headings.get(original["parent"])
            heading = parent
            covered = sorted(observed.intersection(range(start, end)))
            for _, consecutive in groupby(enumerate(covered), key=lambda pair: pair[1] - pair[0]):
                indices = [line for _, line in consecutive]
                first, stop = indices[0], indices[-1] + 1
                body = "".join(lines[first:stop])
                if not body.strip():
                    continue
                identifier = f"s{source_index}_{first + 1}_{stop}"
                nodes.append({"id": identifier, "parent": parent, "source": source, "refs": [],
                              "text": f"[lines {first + 1}-{stop}]\n{body}"})
                if first == start and markdown.HEADING.match(lines[start]):
                    heading = identifier
            headings[original["id"]] = heading
    return nodes


class Projection(pilot.Projection):
    def __init__(self, arm, task, revision, workspace):
        if arm not in ("stock", "simplified"):
            raise ValueError("Expected stock or simplified projection")
        super().__init__("stock", task, revision, workspace)
        self.enabled = arm == "simplified"

    def __call__(self, messages, **kwargs):
        sent = super().__call__(messages, **kwargs)
        if not self.enabled:
            return sent

        runtime = kwargs["runtime"]
        reads = []
        for index, message in enumerate(sent):
            if message["role"] != "tool":
                continue
            block_ids = kwargs["tool_evidence"].get(message["tool_call_id"], ())
            blocks = [runtime.get_block(block_id) for block_id in block_ids]
            blocks = [block for block in blocks if block.is_valid()]
            if blocks:
                reads.append((index, blocks))

        older = reads[:-1]
        old_bytes = sum(len(sent[index]["content"].encode()) for index, _ in older)
        if old_bytes <= BUDGET:
            return sent

        by_source = defaultdict(list)
        for _, blocks in older:
            for block in blocks:
                ref, = block.source_set
                by_source[ref.object_id].append(block)
        nodes = observed_nodes(self.workspace.root, by_source)
        if not nodes:
            return sent

        question = next(message["content"] for message in messages if message["role"] == "user")
        selection = project({"question": question, "nodes": nodes},
                            "flat_path_rank", BUDGET - len(NOTICE.encode()))
        if not selection["selected_ids"]:
            return sent
        compact = [dict(message) for message in sent]
        for index, _ in older:
            compact[index]["content"] = ""
        compact[older[-1][0]]["content"] = NOTICE + selection["rendered"]
        before, after = len(pilot.canonical(sent)), len(pilot.canonical(compact))
        if after >= before:
            return sent
        self.records[-1].update(changed_projection=True, older_input_bytes=old_bytes,
                                charged_bytes=len(NOTICE.encode()) + selection["charged_bytes"],
                                saved_request_bytes=before - after,
                                kept_newest_read_at=reads[-1][0],
                                edited_older_reads=[index for index, _ in older],
                                sent_hash=pilot.digest(pilot.canonical(compact).decode()))
        return compact


def replay_trial(task, arm, destination, archived, actions):
    wires = []
    modern = "range" in actions[0]
    encode = partial.wire_messages if modern else pilot.serialized_messages
    action = partial.action if modern else pilot.action

    def chat(messages, tools):
        wires.append(encode(messages))
        return pilot.LLMResponse("", [action(actions[len(wires) - 1], len(wires))],
                                 usage=pilot.TokenUsage(0, 0, 0))

    if "after" in task:
        workspace = partial.Workspace if modern else pilot.Workspace
        with patch.multiple(pilot, Projection=Projection, Workspace=workspace, SYSTEM=archived[0][0]["content"]):
            _, records = pilot.run_trial(task, arm, destination, chat)
    else:
        with patch.object(partial_sections, "Projection", Projection):
            _, records = ownership_eval.run_trial(task, arm, destination, chat)
    if len(wires) != len(archived):
        raise ValueError("The fixed action history did not finish: " + task["id"])
    return wires, records


def replay(batches, output):
    native = pilot.native
    totals, adjustments = Counter(), []
    with TemporaryDirectory(prefix="concord-simplified-") as temporary:
        for index, batch in enumerate(batches):
            folder = native.ROOT / "runs" / batch
            _, tasks = pilot.load_frozen(folder)
            tasks = {task["id"]: task for task in tasks}
            for row in native.load(folder / "summary.json")["trials"]:
                if row["arm"] != "stock" or row.get("mode") == "fixed":
                    continue
                task = tasks[row["project"]]
                archived, actions = structure_analysis.read_trace(folder / "trials" / (task["id"] + "--stock"),
                                                                   row["requests"])
                root = Path(temporary) / str(index) / task["id"]
                stock, _ = replay_trial(task, "stock", root / "stock", archived, actions)
                if stock != archived:
                    raise ValueError("Original request did not replay exactly: " + task["id"])
                slim, records = replay_trial(task, "simplified", root / "simplified", archived, actions)
                totals.update(trajectories=1, requests=len(stock))
                for number, (old, new, record) in enumerate(zip(stock, slim, records, strict=True), 1):
                    if not record["changed_projection"]:
                        if old != new:
                            raise ValueError("Inactive projection changed the request")
                        continue
                    edited = set(record["edited_older_reads"])
                    if len(old) != len(new) or any(a != b for i, (a, b) in enumerate(zip(old, new, strict=True))
                                                   if i not in edited):
                        raise ValueError("Projection touched something other than an older read")
                    if record["kept_newest_read_at"] in edited or record["charged_bytes"] > BUDGET:
                        raise ValueError("Newest read or budget invariant failed")
                    markers = task.get("support") or [task["anchors"][int(record["after_revision"])]]
                    stock_text = "\n".join(m["content"] for m in old if m["content"].startswith(structure_analysis.TOOL_RESULT))
                    slim_text = "\n".join(m["content"] for m in new if m["content"].startswith(structure_analysis.TOOL_RESULT))
                    lost = [marker for marker in markers if marker in stock_text and marker not in slim_text]
                    final = actions[number - 1]["action"] == "answer" and number == len(stock)
                    saved = len(pilot.canonical(old)) - len(pilot.canonical(new))
                    totals.update(projected_requests=1, final_projected_requests=int(final),
                                  saved_request_bytes=saved, older_input_bytes=record["older_input_bytes"],
                                  selected_evidence_bytes=record["charged_bytes"], requests_losing_markers=int(bool(lost)),
                                  final_requests_losing_markers=int(final and bool(lost)))
                    adjustments.append({"batch": batch, "task": task["id"], "request": number,
                                        "final_answer": final, "lost_markers": lost, "saved_request_bytes": saved})
    native.save(output, {"totals": dict(totals), "adjustments": adjustments, "new_model_requests": 0})
    print(dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", action="append", help="Replay only the named archived batch (repeatable)")
    args = parser.parse_args()
    replay(args.batch or RUNS, args.output.resolve())
