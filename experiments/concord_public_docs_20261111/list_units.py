"""Complete clipped leaf list items from the current Markdown source."""

from collections import defaultdict
from functools import lru_cache
import json
import re
import subprocess

from . import partial, pilot


EXTRA_BYTES = 384
PANDOC_ARGS = ("pandoc", "--from=commonmark+sourcepos", "--to=json")
LIST_TYPES = {"BulletList", "OrderedList"}
LIST_MARKER = re.compile(r"^(?:\s*> ?)*\s*(?:[-+*]|\d{1,9}[.)])(?:[ \t]|$)")
SOURCE_POS = re.compile(r"(\d+):\d+-(\d+):(\d+)")


def blocks_in(value):
    if isinstance(value, dict):
        yield value
        yield from blocks_in(value.get("c"))
    elif isinstance(value, list):
        for entry in value:
            yield from blocks_in(entry)


def block_span(block):
    if block["t"] not in {"Div", "CodeBlock"}:
        return None
    position = dict(block["c"][0][2]).get("data-pos", "")
    spans = [(int(first) - 1, int(last) - (int(column) == 1))
             for first, last, column in SOURCE_POS.findall(position)]
    return (min(start for start, _ in spans), max(end for _, end in spans)) if spans else None


@lru_cache(maxsize=12)
def index_list_items(content):
    """Map source lines to their smallest complete leaf item, using CommonMark positions."""
    raw = subprocess.run(PANDOC_ARGS, input=content.encode(), capture_output=True, check=True, timeout=30)
    lines = content.splitlines(keepends=True)
    by_line = {}
    for block in blocks_in(json.loads(raw.stdout)["blocks"]):
        kind = block["t"]
        if kind not in LIST_TYPES:
            continue
        items = block["c"] if kind == "BulletList" else block["c"][1]
        for item in items:
            if any(child["t"] in LIST_TYPES for child in blocks_in(item)):
                continue  # Nested leaf items are indexed separately.
            spans = [block_span(part) for part in item]
            if not spans or any(span is None for span in spans):
                continue
            first = min(start for start, _ in spans)
            end = min(len(lines), max(stop for _, stop in spans))
            while first < end and not lines[end - 1].strip():
                end -= 1
            if not 0 <= first < end <= len(lines) or not LIST_MARKER.match(lines[first]):
                continue
            for line in range(first, end):
                if line in by_line:
                    raise ValueError("CommonMark leaf list ranges overlap")
                by_line[line] = (first, end)
    return lines, by_line


def complete_extent(start, end, lines, by_line, observed, allowance):
    count = used = 0
    candidates = dict.fromkeys((by_line.get(start), by_line.get(end - 1)))
    for extent in candidates:
        if extent is None:
            continue
        first, stop = extent
        if (start <= first and stop <= end) or observed.issuperset(range(first, stop)):
            continue
        extra = "".join(lines[first:start] + lines[end:stop])
        size = len(extra.encode())
        if extra.strip() and size <= allowance - used:
            start, end = min(start, first), max(end, stop)
            observed.update(range(first, stop))
            used += size
            count += 1
    return start, end, count, used


class Projection(pilot.Projection):
    def __init__(self, arm, task, revision, workspace):
        super().__init__("stock", task, revision, workspace)
        self.enabled = arm == "list_unit"
        self.index = {}

    def current_index(self, ref):
        filename = ref.object_id
        cached = self.index.get(filename)
        if cached is None or cached[0] != ref.version:
            content = (self.workspace.root / filename).read_text()
            if pilot.digest(content) != ref.version:
                raise ValueError("Markdown index differs from the current Concord source: " + filename)
            cached = (ref.version, index_list_items(content))
            self.index[filename] = cached
        return cached[1]

    def __call__(self, messages, **kwargs):
        started = pilot.perf_counter()
        sent = super().__call__(messages, **kwargs)
        completed = added_bytes = 0
        if self.enabled:
            runtime = kwargs["runtime"]
            indexed = []
            observed = defaultdict(set)
            for message in sent:
                if message["role"] != "tool":
                    continue
                ids = kwargs["tool_evidence"].get(message["tool_call_id"], ())
                blocks = [runtime.get_block(block_id) for block_id in ids]
                blocks = [block for block in blocks if block.is_valid()]
                if not blocks:
                    continue
                indexed.append((message, blocks))
                for block in blocks:
                    ref, = block.source_set
                    observed[ref.object_id, ref.version].update(range(ref.span.start_line - 1, ref.span.end_line))
            for message, blocks in indexed:
                sections, remaining = [], EXTRA_BYTES
                changed = False
                for block in blocks:
                    ref, = block.source_set
                    start, end = ref.span.start_line - 1, ref.span.end_line
                    body = block.content
                    if block.metadata.get("title") in partial.NARROW:
                        lines, index = self.current_index(ref)
                        if "".join(lines[start:end]) != body:
                            raise ValueError("List index does not reproduce the current Concord slice")
                        start, end, count, used = complete_extent(
                            start, end, lines, index, observed[ref.object_id, ref.version], remaining)
                        if count:
                            body = "".join(lines[start:end])
                            remaining -= used
                            completed += count
                            added_bytes += used
                            changed = True
                    sections.append(f"{ref.object_id} [lines {start + 1}-{end}]\n{body}")
                if changed:
                    message["content"] = "\n".join(sections)
        self.records[-1].update(changed_projection=bool(completed), list_items_completed=completed,
                                added_body_bytes=added_bytes, sent_hash=pilot.digest(pilot.canonical(sent).decode()),
                                local_projection_seconds=pilot.perf_counter() - started)
        return sent
