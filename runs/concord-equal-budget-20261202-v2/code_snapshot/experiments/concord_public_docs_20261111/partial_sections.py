"""Test section grouping and bounded paragraph completion on free searches."""

import argparse
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import markdown, partial, pilot


ARMS = ("stock", "grouped")
EXTRA_BYTES = 384
BASE_SCORE = pilot.score


@dataclass(frozen=True)
class Part:
    start: int
    end: int
    section: str | None
    can_complete: bool


class SectionIndex:
    def __init__(self, source, content):
        self.lines = content.splitlines(keepends=True)
        self.paths = partial.paths_by_line(source, content)
        self.by_line = []
        start = 0
        for node in markdown.nodes(source, content):
            lines = node["text"].splitlines(keepends=True)
            heading = markdown.HEADING.match(lines[0])
            section = node["id"] if heading else node["parent"]
            part = Part(start, start + len(lines), section,
                        bool(node["text"].strip() and not heading and not markdown.FENCE.match(lines[0])))
            self.by_line.extend([part] * len(lines))
            start = part.end

    def render(self, ref, content, allowance):
        start, end = ref.span.start_line - 1, ref.span.end_line
        if not 0 <= start < end <= len(self.lines) or "".join(self.lines[start:end]) != content:
            raise ValueError("Section index does not reproduce the current Concord slice")
        original_start, original_end = start, end
        used, completions = 0, 0
        for part in dict.fromkeys((self.by_line[start], self.by_line[end - 1])):
            extra = "".join(self.lines[part.start:start] + self.lines[end:part.end])
            size = len(extra.encode())
            if part.can_complete and extra.strip() and size <= allowance - used:
                start, end = min(start, part.start), max(end, part.end)
                used += size
                completions += 1

        sections = []
        for _, lines in groupby(range(start, end), key=lambda line: self.by_line[line].section):
            first, *rest = lines
            stop = (rest[-1] if rest else first) + 1
            path = self.paths[first]
            header = f"{ref.object_id} [lines {first + 1}-{stop}]"
            if path:
                header += " [section " + " > ".join(path) + "]"
            if first < original_start or stop > original_end:
                header += f" [paragraph completed around requested lines {original_start + 1}-{original_end}]"
            sections.append(header + "\n" + "".join(self.lines[first:stop]))
        return "\n".join(sections), len(sections) - 1, completions, used


class Projection(pilot.Projection):
    def __init__(self, arm, task, revision, workspace):
        super().__init__("stock", task, revision, workspace)
        self.grouped = arm == "grouped"
        self.index = {}

    def section_index(self, ref):
        source = ref.object_id
        cached = self.index.get(source)
        if cached is None or cached[0] != ref.version:
            content = (self.workspace.root / source).read_text()
            if pilot.digest(content) != ref.version:
                raise ValueError("Section index and Concord excerpt differ in version: " + source)
            cached = (ref.version, SectionIndex(source, content))
            self.index[source] = cached
        return cached[1]

    def __call__(self, messages, **kwargs):
        started = pilot.perf_counter()
        sent = super().__call__(messages, **kwargs)
        excerpts, splits, completions, added_bytes = 0, 0, 0, 0
        if self.grouped:
            for message in sent:
                if message["role"] != "tool":
                    continue
                ids = kwargs["tool_evidence"].get(message["tool_call_id"], ())
                if not ids:
                    continue
                sections, allowance = [], EXTRA_BYTES
                for block_id in ids:
                    block = kwargs["runtime"].get_block(block_id)
                    if not block.is_valid():
                        continue
                    ref, = block.source_set
                    if block.metadata.get("title") in partial.NARROW:
                        rendered, extra_sections, paragraphs, used = self.section_index(ref).render(
                            ref, block.content, allowance)
                        allowance -= used
                        excerpts += 1
                        splits += extra_sections > 0
                        completions += paragraphs
                        added_bytes += used
                    else:
                        rendered = (f"{ref.object_id} [lines {ref.span.start_line}-{ref.span.end_line}]\n"
                                    + block.content)
                    sections.append(rendered)
                message["content"] = "\n".join(sections)
        self.records[-1].update(
            changed_projection=bool(excerpts), grouped_excerpts=excerpts, split_excerpts=splits,
            completed_paragraphs=completions, added_body_bytes=added_bytes,
            sent_hash=pilot.digest(pilot.canonical(sent).decode()),
            local_projection_seconds=pilot.perf_counter() - started,
        )
        return sent


def score(task, arm, result, records, used):
    def bare_fields(text):
        fields = [field.strip() for field in text.split("|")]
        return [field[1:-1] if len(field) >= 2 and field[0] in "\"'`" and field[-1] == field[0]
                else field for field in fields]

    row = BASE_SCORE(task, arm, result, records, used)
    row["correct_ignoring_field_quotes"] = bare_fields(row["answer"]) == bare_fields(row["gold"])
    for key in ("grouped_excerpts", "split_excerpts", "completed_paragraphs", "added_body_bytes"):
        row[key] = sum(record[key] for record in records)
    return row


def preflight():
    path = "manual.md"
    before = ("# Manual\n\n## Former Area\n\nRule: weekdays only.\n" + "More details.\n" * 8
              + "Quota is 16.\n\n## Other Area\n\nQuota is 12.\n")
    after = before.replace("Former Area", "Current Area").replace("weekdays", "weekends")
    task = {"files": {path: before}, "target": path, "after": after, "anchors": ["Quota is 16."],
            "question": "What is the documented quota?"}
    with TemporaryDirectory(prefix="concord-grouped-preflight-") as tmp:
        for arm in ARMS:
            seen = []

            def chat(messages, tools):
                seen.append([message["content"] for message in messages if message["role"] == "tool"])
                actions = (
                    {"action": "grep", "path": path, "text": "Quota is 16.", "range": None},
                    {"action": "read_file", "path": path, "text": None,
                     "range": {"start_line": 14, "end_line": 14}},
                    {"action": "answer", "path": None, "text": "16", "range": None},
                )
                return pilot.LLMResponse("", [partial.action(actions[len(seen) - 1], len(seen))])

            result, records = pilot.run_trial(task, arm, Path(tmp) / arm, chat)
            if result.final_answer != "16" or len(seen) != 3 or len(result.race_events) != 1:
                raise ValueError("Grouped preflight did not exercise the expected native update")
            if arm == "grouped" and (
                "Manual > Former Area" not in seen[1][0] or "Rule: weekdays only." not in seen[1][0]
                or "## Other Area" not in seen[1][0] or records[1]["split_excerpts"] != 1
                or any("Rule: weekends only." not in excerpt or "Manual > Current Area" not in excerpt
                       or "weekdays" in excerpt or "Former Area" in excerpt for excerpt in seen[2])
                or records[2]["completed_paragraphs"] != 2
            ):
                raise ValueError("Split and completed excerpts did not track the current section and rule")
            if arm == "stock" and (any("Rule:" in excerpt for turn in seen for excerpt in turn)
                                   or any(record["changed_projection"] for record in records)):
                raise ValueError("Control unexpectedly received extra context")
    print("Passed native cross-section, bounded completion and rule-revision preflight", flush=True)


def prepare(output):
    native = pilot.native
    cfg = pilot.load_config()
    cfg.require_model()
    official = native.verify_official()
    previous = native.ROOT / "runs/concord-tree-public-docs-20261111-sections-v1"
    control = native.ROOT / "runs/concord-tree-public-docs-partial-20261111-v3"
    checksum = native.load(previous / "protocol.json")["tasks_sha256"]
    if native.sha(previous / "tasks.json") != checksum:
        raise ValueError("Archived audit tasks changed")
    tasks = native.load(previous / "tasks.json")
    baseline = native.load(control / "protocol.json")["source_hashes"]
    if any(native.sha(native.ROOT / name) != expected for name, expected in baseline.items()):
        raise ValueError("The paired control code changed")
    name = str(Path(__file__).resolve().relative_to(native.ROOT))
    code = {**baseline, name: native.sha(native.ROOT / name)}
    trials = [{"project": i, "arm": arm} for i in range(len(tasks))
              for arm in (ARMS if i % 2 == 0 else ARMS[::-1])]
    preflight()
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "tasks.json", tasks)
    if native.sha(output / "tasks.json") != checksum:
        raise ValueError("Audit questions differ from the archived batch")
    for name, expected in code.items():
        payload = (native.ROOT / name).read_bytes()
        if pilot.sha256(payload).hexdigest() != expected:
            raise ValueError("Code changed during preparation: " + name)
        snapshot = output / "code_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("xb") as stream:
            stream.write(payload)
    native.save(output / "protocol.json", {
        "model": cfg.model, "base_url": cfg.base_url, "budget_guard": 350000, "max_requests": 132,
        "official": official, "source_hashes": code, "tasks_sha256": checksum, "trials": trials,
        "arms": {"stock": "Current Concord observations with path and line numbers.",
                 "grouped": "Narrow excerpts split at section boundaries with bounded completion of clipped text blocks."},
        "bounds": "All six archived audit questions, with free search and read strategy. Full reads remain complete. "
                  "Local indexing uses current source bytes and does not consult the question or answer. "
                  f"At most {EXTRA_BYTES} added body bytes per tool return. Both arms use the same tool interface. "
                  "Report exact answers and a secondary comparison ignoring matched outer field quotes.",
    })
    print(f"Frozen {len(tasks)} existing audit questions and {len(trials)} paired trajectories", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("prepare", "live", "audit"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with patch.multiple(pilot, ARMS=ARMS, SYSTEM=partial.SYSTEM, SCHEMA=partial.SCHEMA, action=partial.action,
                        serialized_messages=partial.wire_messages, Projection=Projection,
                        Workspace=partial.Workspace, score=score):
        if args.command == "prepare":
            prepare(args.output.resolve())
        else:
            pilot.run(args.output.resolve(), replay=args.command == "audit")


if __name__ == "__main__":
    main()
