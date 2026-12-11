"""Paired free-search experiment with section paths on current excerpts."""

import argparse
from pathlib import Path, PurePosixPath
import re
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import markdown, pilot


ARMS = ("stock", "scope")
NARROW = {"line_range", "grep_excerpt"}
BASE_ACTION = pilot.action
BASE_WIRE = pilot.serialized_messages
SYSTEM = pilot.SYSTEM.replace(
    "optionally with inclusive start_line and end_line.",
    "with range=null for the whole file, or range={start_line, end_line} for an "
    "inclusive line range with start_line <= end_line.",
)
LINE = {"type": "integer", "minimum": 1}
SCHEMA = {
    **pilot.SCHEMA,
    "required": ["action", "path", "text", "range"],
    "properties": {
        **{key: pilot.SCHEMA["properties"][key] for key in ("action", "path", "text")},
        "range": {
            "type": ["object", "null"], "additionalProperties": False,
            "required": ["start_line", "end_line"],
            "properties": {"start_line": LINE, "end_line": LINE},
        },
    },
}


def action(value, number):
    fields = {key: value[key] for key in ("action", "path", "text")}
    return BASE_ACTION({**fields, **(value["range"] or {"start_line": None, "end_line": None})}, number)


def wire_messages(messages):
    wire = BASE_WIRE(messages)
    for original, sent in zip(messages, wire, strict=True):
        if original.get("tool_calls"):
            value = pilot.native._strict_json(sent["content"])
            start, end = value.pop("start_line"), value.pop("end_line")
            value["range"] = None if start is None else {"start_line": start, "end_line": end}
            sent["content"] = pilot.canonical(value).decode()
    return wire


class Workspace(pilot.Workspace):
    def glob(self, text):
        pattern = text or "*.md"
        matches = [source for source in self.sources if PurePosixPath(source).full_match(pattern)]
        return pilot.ToolResult(text="\n".join(matches) or "No matching paths.")


def paths_by_line(source, content):
    """Use the existing Markdown parser and attach only ancestor headings."""
    paths, by_node = [], {None: ()}
    for node in markdown.nodes(source, content):
        parents = by_node[node["parent"]]
        lines = node["text"].splitlines()
        heading = markdown.HEADING.match(lines[0])
        if heading:
            title = re.sub(r"[ \t]+#+$", "", heading[2].strip())
            by_node[node["id"]] = (*parents, title)
            paths.append(parents)  # The heading itself is already in this line.
            paths.extend([by_node[node["id"]]] * (len(lines) - 1))
        else:
            by_node[node["id"]] = parents
            paths.extend([parents] * len(lines))
    return paths


class Projection(pilot.Projection):
    def __init__(self, arm, task, revision, workspace):
        super().__init__("stock", task, revision, workspace)
        self.show_scope = arm == "scope"
        self.index = {}

    def excerpt_path(self, ref):
        source = ref.object_id
        cached = self.index.get(source)
        if cached is None or cached[0] != ref.version:
            content = (self.workspace.root / source).read_text()
            if pilot.digest(content) != ref.version:
                raise ValueError("Section index and Concord excerpt differ in version: " + source)
            cached = (ref.version, paths_by_line(source, content))
            self.index[source] = cached
        return cached[1][ref.span.start_line - 1]

    def __call__(self, messages, **kwargs):
        started = pilot.perf_counter()
        sent = super().__call__(messages, **kwargs)
        excerpts, heading_bytes = 0, 0
        if self.show_scope:
            for message in sent:
                if message["role"] != "tool":
                    continue
                ids = kwargs["tool_evidence"].get(message["tool_call_id"], ())
                if not ids:
                    continue
                sections = []
                for block_id in ids:
                    block = kwargs["runtime"].get_block(block_id)
                    if not block.is_valid():
                        continue
                    ref, = block.source_set
                    section = f"{ref.object_id} [lines {ref.span.start_line}-{ref.span.end_line}]\n"
                    if block.metadata.get("title") in NARROW:
                        scope = self.excerpt_path(ref)
                        if scope:
                            label = "Section path: " + " > ".join(scope) + "\n"
                            section += label
                            heading_bytes += len(label.encode())
                            excerpts += 1
                    sections.append(section + block.content)
                message["content"] = "\n".join(sections)
        self.records[-1].update(
            changed_projection=bool(excerpts), scoped_excerpts=excerpts, heading_bytes=heading_bytes,
            sent_hash=pilot.digest(pilot.canonical(sent).decode()),
            local_projection_seconds=pilot.perf_counter() - started,
        )
        return sent


def preflight():
    path = "manual.md"
    before = "# Manual\n\n## Former Area\n\n" + "Background.\n\n" * 10 + "Quota is 16.\n"
    after = before.replace("Former Area", "Current Area")
    task = {"files": {path: before}, "target": path, "after": after, "anchors": ["Quota is 16."],
            "question": "What is the documented quota?"}
    with TemporaryDirectory(prefix="concord-partial-preflight-") as tmp:
        for arm in ARMS:
            seen = []

            def chat(messages, tools):
                seen.append([message["content"] for message in messages if message["role"] == "tool"])
                values = (
                    {"action": "glob", "path": None, "text": "**/*.md", "range": None},
                    {"action": "grep", "path": path, "text": "Quota", "range": None},
                    {"action": "read_file", "path": path, "text": None,
                     "range": {"start_line": 25, "end_line": 25}},
                    {"action": "answer", "path": None, "text": "16", "range": None},
                )
                return pilot.LLMResponse("", [action(values[len(seen) - 1], len(seen))])

            result, records = pilot.run_trial(task, arm, Path(tmp) / arm, chat)
            if result.final_answer != "16" or len(seen) != 4 or len(result.race_events) != 1:
                raise ValueError("Partial-read preflight did not complete the expected trajectory")
            if seen[1] != [path]:
                raise ValueError("Recursive Markdown glob missed the root-level file")
            if not all("Quota is 16." in excerpt for turn in seen[2:] for excerpt in turn[1:]):
                raise ValueError("A partial read lost the original evidence")
            if arm == "scope" and (
                "Manual > Former Area" not in seen[2][1]
                or not all("Manual > Current Area" in excerpt for excerpt in seen[3][1:])
                or any("Former Area" in excerpt for excerpt in seen[3])
                or [row["scoped_excerpts"] for row in records] != [0, 0, 1, 2]
            ):
                raise ValueError("Section path did not follow a heading-only source update")
            if arm == "stock" and any(row["scoped_excerpts"] for row in records):
                raise ValueError("Control unexpectedly received a section path")
    print("Passed paired glob, grep, line-range and heading-only revision preflight", flush=True)


def prepare(output):
    cfg = pilot.load_config()
    cfg.require_model()
    native = pilot.native
    official = native.verify_official()
    reference = native.ROOT / "runs/concord-tree-public-docs-20261111-cross-v1"
    expected = native.load(reference / "protocol.json")["tasks_sha256"]
    if native.sha(reference / "tasks.json") != expected:
        raise ValueError("Archived cross-document tasks changed")
    tasks = native.load(reference / "tasks.json")
    preflight()

    files = set()
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if name.startswith(("experiments.", "agentip.")) and filename:
            path = Path(filename).resolve()
            if path.is_relative_to(native.ROOT):
                files.add(path)
    files.add(Path(__file__).resolve())
    source_hashes = {str(path.relative_to(native.ROOT)): native.sha(path) for path in sorted(files)}
    trials = [{"project": i, "arm": arm} for i in range(len(tasks))
              for arm in (ARMS if i % 2 == 0 else ARMS[::-1])]
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "tasks.json", tasks)
    if native.sha(output / "tasks.json") != expected:
        raise ValueError("Frozen task bytes differ from the previous experiment")
    for name, checksum in source_hashes.items():
        payload = (native.ROOT / name).read_bytes()
        if pilot.sha256(payload).hexdigest() != checksum:
            raise ValueError("Experiment code changed during preparation: " + name)
        snapshot = output / "code_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("xb") as stream:
            stream.write(payload)
    native.save(output / "protocol.json", {
        "model": cfg.model, "base_url": cfg.base_url, "budget_guard": 350000, "max_requests": 132,
        "official": official, "source_hashes": source_hashes, "tasks_sha256": expected, "trials": trials,
        "arms": {"stock": "Current Concord observations with path and line numbers.",
                 "scope": "Same observations with the ancestor heading path at the first excerpt line."},
        "bounds": "No required read strategy or answer-driven selection. Full reads are complete in both arms. "
                  "Section paths are deterministically indexed from the exact current file revision. "
                  "Search and range results retain their verbatim bodies. Both arms use a nullable range object. "
                  "Both arms use recursive glob semantics, including root files for **/*.md. "
                  "Exact answer scoring and ten native events per trajectory, plus answer-boundary reissue.",
    })
    print(f"Frozen {len(tasks)} existing tasks and {len(trials)} paired trajectories", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("preflight", "prepare", "live", "audit"))
    cli.add_argument("output", nargs="?", type=Path)
    args = cli.parse_args()
    if args.command != "preflight" and args.output is None:
        cli.error("output is required")
    with patch.multiple(pilot, ARMS=ARMS, SYSTEM=SYSTEM, SCHEMA=SCHEMA, action=action,
                        serialized_messages=wire_messages, Projection=Projection, Workspace=Workspace):
        if args.command == "preflight":
            preflight()
        elif args.command == "prepare":
            prepare(args.output.resolve())
        else:
            pilot.run(args.output.resolve(), replay=args.command == "audit")


if __name__ == "__main__":
    main()
