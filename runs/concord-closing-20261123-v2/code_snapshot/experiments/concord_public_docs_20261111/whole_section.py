"""Select complete explicitly named branches from older whole-file observations."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import re

from . import markdown, pilot, projection_replay


NOTICE = "[Other sections of an earlier full read were omitted. The file remains available.]"
ARMS = ("stock", "tree", "merged", "both")


@lru_cache(maxsize=64)
def retained_ranges(source, content, question):
    nodes = markdown.nodes(source, content)
    parents = {node["id"]: node["parent"] for node in nodes}
    titles, groups = {}, defaultdict(set)
    for node in nodes:
        heading = markdown.HEADING.match(node["text"].splitlines()[0])
        if heading:
            title = re.sub(r"\s+\{#[^}]+\}\s*$", "", heading[2])
            titles[node["id"]] = markdown.tokens(title)
            groups[node["parent"]].add(node["id"])
    freq = Counter(titles.values())
    terms = markdown.tokens(question)
    quoted = {markdown.tokens(match[1]) for match in re.finditer(r"`([^`\n]+)`", question)}
    protected = set()
    for key, title in titles.items():
        if not title or freq[title] != 1:
            continue
        if title in quoted or (len(title) >= 2 and any(
                terms[i:i + len(title)] == title for i in range(len(terms) - len(title) + 1))):
            while key is not None:
                protected.add(key)
                key = parents[key]
    hidden = set()
    for siblings in groups.values():
        if protected & siblings:
            hidden.update(siblings - protected)
    ranges, start = [], 1
    for node in nodes:
        end = start + len(node["text"].splitlines()) - 1
        if node["parent"] in hidden:
            hidden.add(node["id"])
        if node["id"] not in hidden:
            if ranges and ranges[-1][1] + 1 == start:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((start, end))
        start = end + 1
    return tuple(ranges) if hidden else ()


def trim(block, question):
    if block.metadata.get("title") != "full_markdown" or len(block.content.encode()) <= markdown.BUDGET:
        return [block]
    ref, = block.source_set
    lines = block.content.splitlines(keepends=True)
    if (ref.span.start_line, ref.span.end_line) != (1, len(lines)):
        raise ValueError("Whole-file observation has inconsistent bounds")
    ranges = retained_ranges(ref.object_id, block.content, question)
    if not ranges:
        return [block]
    return [replace(block, content="".join(lines[start-1:end]), source_set=(replace(
        ref, span=replace(ref.span, start_line=start, end_line=end), locator=None),)) for start, end in ranges]


def render(blocks):
    parts = []
    for block in blocks:
        ref, = block.source_set
        parts.append(f"{ref.object_id} [lines {ref.span.start_line}-{ref.span.end_line}]\n{block.content}")
    return "\n".join(parts)


class Projection(projection_replay.ContainedProjection):
    def __init__(self, arm, task, revision, workspace):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("stock", task, revision, workspace)
        self.method = arm

    def __call__(self, messages, **kwargs):
        sent = pilot.Projection.__call__(self, messages, **kwargs)
        if self.method == "stock":
            return sent
        reads = []
        for index, message in enumerate(sent):
            if message["role"] == "tool":
                ids = kwargs["tool_evidence"].get(message["tool_call_id"], ())
                blocks = [kwargs["runtime"].get_block(key) for key in ids]
                valid = [block for block in blocks if block.is_valid()]
                if valid:
                    reads.append((index, valid))
        if len(reads) < 2:
            return sent
        before = len(pilot.canonical(sent))
        question = next(m["content"] for m in messages if m["role"] == "user")
        older, modified = [], []
        for index, blocks in reads[:-1]:
            kept = blocks
            if self.method in ("tree", "both"):
                kept = [part for block in blocks for part in trim(block, question)]
                if kept != blocks:
                    sent[index]["content"] = render(kept)
                    modified.append(index)
            older.append((index, kept))
        if self.method in ("merged", "both"):
            sent = self.merge_overlaps(sent, older, reads[-1][1])
        record = self.records[-1]
        if modified:
            sent[modified[-1]]["content"] += "\n" + NOTICE
        saved = before - len(pilot.canonical(sent))
        record.update(bindings=len(modified), tree_reads=len(modified), saved_request_bytes=saved,
                      changed_projection=bool(modified or record.get("removed_excerpts")),
                      sent_hash=pilot.digest(pilot.canonical(sent).decode()))
        return sent
