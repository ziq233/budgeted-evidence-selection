"""Paired offline continuation from frozen reads. Run as a module with the Concord venv."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

from experiments.concord_public_docs_20261111 import pilot, reread_cost

ARMS = ("carry", "validate")
LIMIT = 1200
CASES = Path(__file__).resolve().parent / "cases"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sources(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def text_bytes(value):
    return len(value.encode("utf-8"))


@contextmanager
def trace_io(runtime):
    """Count actual runtime text reads and hashes, excluding fixture setup and scoring."""
    counter = {"read_text_calls": 0, "read_text_utf8_bytes": 0, "hash_calls": 0,
               "hashed_utf8_bytes": 0, "reads_by_path": Counter()}
    read = Path.read_text
    digest = runtime._version_for_content

    def counted_read(path, *args, **kwargs):
        value = read(path, *args, **kwargs)
        name = path.relative_to(runtime.workspace_root).as_posix()
        counter["reads_by_path"][name] += 1
        counter["read_text_calls"] += 1
        counter["read_text_utf8_bytes"] += text_bytes(value)
        return value

    def counted_digest(content):
        counter["hash_calls"] += 1
        counter["hashed_utf8_bytes"] += text_bytes(content)
        return digest(content)

    with patch.object(Path, "read_text", counted_read), patch.object(runtime, "_version_for_content", counted_digest):
        yield counter


def block_info(block):
    ref, = block.source_set
    return {"path": ref.object_id, "start": ref.span.start_line, "end": ref.span.end_line,
            "version": ref.version, "state": block.state.value}


def points(spans):
    return {(path, n) for path, intervals in spans.items() for lo, hi in intervals for n in range(lo, hi + 1)}


def initial(project, question, old_reads, arm):
    """No annotations, answers or diff information are available to this policy."""
    if arm not in ARMS or not old_reads:
        raise ValueError("Expected a known arm and a nonempty read history")
    old, new = project / "old", project / "new"
    runtime = pilot.native.BlockContextRuntime(old)
    workspace = pilot.Workspace(old, sources(old), runtime)
    doc = runtime.new_document()
    messages = [{"role": "user", "content": question}]
    evidence, read_ids, before = {}, [], []
    with trace_io(runtime) as historical_io:
        for i, span in enumerate(old_reads):
            path, lo, hi = span["path"], span["start"], span["end"]
            if not 1 <= lo <= hi:
                raise ValueError(span)
            result = workspace.read_file(path, lo, hi)
            block = result.block
            doc.add_block(block)
            read_ids.append(block.id)
            before.append(block_info(block))
            call_id = f"previous-read-{i + 1}"
            evidence[call_id] = (block.id,)
            messages.extend([{"role": "assistant", "content": f"read_file({path}, lines {lo}-{hi})"},
                             {"role": "tool", "tool_call_id": call_id, "content": result.text}])

    # Swap snapshots silently. No path, changed-source list or write notification
    # from this environment transition is handed to either arm.
    runtime.workspace_root = new.resolve(strict=True)
    workspace.root = runtime.workspace_root
    with trace_io(runtime) as validation_io:
        if arm == "validate":
            for block_id in read_ids:
                runtime.validate_before_use(block_id)
    after = [block_info(runtime.get_block(key)) for key in read_ids]
    # Reuse the published coverage projection, with the latest valid tool read
    # protected and earlier outputs charged (merged and selected when needed).
    projection = reread_cost.Projection("coverage", {"question": question},
                                        SimpleNamespace(events=["snapshot installed"]), workspace)
    with patch.object(reread_cost, "BUDGET", LIMIT), trace_io(runtime) as projection_io:
        rendered = projection(messages, runtime=runtime, document=doc, tool_evidence=evidence)
    record, = projection.records
    visible = points(record["observed"]) - points(record["hidden"])
    visible_lines = {}
    for bid in read_ids:
        block = runtime.get_block(bid)
        if block.is_valid():
            ref, = block.source_set
            for offset, line in enumerate(block.content.splitlines(keepends=True), ref.span.start_line):
                key = ref.object_id, offset
                if key in visible:
                    visible_lines[key] = ref.version, line
    if visible != visible_lines.keys():
        raise ValueError("Projection metadata and observed source lines differ")
    history = [{"role": m["role"], "content": m["content"]} for m in rendered[1:]]
    payload = {"question": question, "history": history}
    audit = {"before": before, "after": after, "budget_active": record["budget_active"],
             "older_charged_bytes": record.get("older_output_bytes", 0), "older_limit": LIMIT,
             "validation_calls": len(read_ids) if arm == "validate" else 0,
             "historical_io": historical_io, "validation_io": validation_io, "projection_io": projection_io,
             "projected_tool_result_bytes": sum(text_bytes(m["content"]) for m in history if m["role"] == "tool"),
             "refresh_notice_bytes": sum(text_bytes(m["content"]) for m in history if m["role"] == "system"),
             "visible_spans": reread_cost.pack(visible)}
    if audit["older_charged_bytes"] > LIMIT:
        raise ValueError("Existing selector exceeded the older-read budget")
    return payload, audit, visible_lines


def coverage(project, spans, visible_lines):
    """Gold used only after the arm has produced its first model-visible payload."""
    if not spans:
        raise ValueError("Empty evaluation annotation")
    evidence = []
    for span in spans:
        path, start, end = span["path"], span["start"], span["end"]
        current = (project / "new" / path).read_text(encoding="utf-8")
        lines = current.splitlines(keepends=True)
        if not 1 <= start <= end <= len(lines):
            raise ValueError(span)
        version = pilot.digest(current)
        same_text, same_version = [], []
        for n in range(start, end + 1):
            observed = visible_lines.get((path, n))
            if observed and observed[1] == lines[n - 1]:
                same_text.append(n)
                if observed[0] == version:
                    same_version.append(n)
        count = end - start + 1
        evidence.append({**span, "size": count, "same_text_at_current_line": len(same_text),
                         "same_text_current_version": len(same_version),
                         "matching_text_ranges": reread_cost.intervals(same_text),
                         "current_version_ranges": reread_cost.intervals(same_version)})
    return {"required_spans": evidence,
            "all_same_text_at_current_lines": all(s["size"] == s["same_text_at_current_line"] for s in evidence),
            "all_current_version": all(s["size"] == s["same_text_current_version"] for s in evidence)}


def score_lookups(initial_coverage, lookups):
    """Accumulate source lines actually returned by the public v2 tool.

    This metric captures cumulative availability, not the model's use of that evidence.
    Each lookup is an unedited lookup() result.
    """
    required, visible = set(), set()
    for span in initial_coverage["required_spans"]:
        path = span["path"]
        required.update((path, n) for n in range(span["start"], span["end"] + 1))
        visible.update(points({path: span["current_version_ranges"]}))
    first = 0 if required <= visible else None
    returned_bytes = 0
    for i, result in enumerate(lookups, 1):
        returned_bytes += result["tool_result_bytes"]
        for span in result["spans"]:
            visible.update((span["path"], n) for n in range(span["start"], span["end"] + 1))
        if first is None and required <= visible:
            first = i
    return {"lookups": len(lookups), "lookup_tool_result_bytes": returned_bytes,
            "current_support_available_by_lookup": first,
            "required_current_lines_available": len(required & visible),
            "required_current_lines_total": len(required)}


def prepare(cases, out):
    official = pilot.native.verify_official()
    projects = sorted(p.parent for p in cases.glob("*/cases.json"))
    if not projects:
        raise ValueError("No case files found")
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"arms": list(ARMS), "budget_older_result_bytes": LIMIT,
                "native_commit": official["commit"], "native_manifest_sha256": official["manifest_sha256"],
                "selector_sha256": pilot.native.sha(reread_cost.__file__), "replay_sha256": pilot.native.sha(__file__),
                "files": {}, "cases": []}
    for project in projects:
        for name in ["cases.json", "provenance.json", *[f"{side}/{p}" for side in ("old", "new")
                                                        for p in sources(project / side)]]:
            manifest["files"][str((project / name).relative_to(cases))] = pilot.native.sha(project / name)
        for case in read_json(project / "cases.json"):
            key = case["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                raise ValueError(key)
            manifest["cases"].append([project.name, key])
            for arm in ARMS:
                folder = out / project.name / key / arm
                payload, audit, lines = initial(project, case["question"], case["old_reads"], arm)
                audit["initial_coverage"] = coverage(project, case["new_evidence"], lines)
                save(folder / "initial.json", payload)
                save(folder / "audit.json", audit)
    save(out / "manifest.json", manifest)
    print(f"Replayed {len(manifest['cases'])} questions in both arms.")


def lookup(project, action, path, text, start, end):
    root = (project / "new").resolve(strict=True)
    runtime = pilot.native.BlockContextRuntime(root)
    workspace = pilot.Workspace(root, sources(root), runtime)
    with trace_io(runtime) as io:
        if action == "glob":
            if path is not None or start is not None or end is not None:
                raise ValueError("glob accepts --text only")
            result = workspace.glob(text)
        elif action == "grep":
            if not text or start is not None or end is not None:
                raise ValueError("grep requires --text and optionally --path")
            result = workspace.grep(path, text)
        elif action == "read_file":
            if not path or text is not None or (start is None) != (end is None):
                raise ValueError("read_file requires --path and optionally both bounds")
            if start is not None and not 1 <= start <= end:
                raise ValueError("Invalid inclusive range")
            result = workspace.read_file(path, start, end)
        else:
            raise ValueError(action)
    spans, fragments = [], []
    for block in result.all_blocks():
        info = block_info(block)
        spans.append({k: info[k] for k in ("path", "start", "end")})
        fragments.append(f"{info['path']} [lines {info['start']}-{info['end']}]\n{block.content}")
    content = "\n".join(fragments) if fragments else result.text
    return {"content": content, "spans": spans, "tool_result_bytes": text_bytes(content), "io": io}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--cases", type=Path, default=CASES)
    prep.add_argument("--out", type=Path, required=True)
    tool = subs.add_parser("lookup")
    tool.add_argument("--project", type=Path, required=True)
    tool.add_argument("--action", choices=("glob", "grep", "read_file"), required=True)
    tool.add_argument("--path")
    tool.add_argument("--text")
    tool.add_argument("--start", type=int)
    tool.add_argument("--end", type=int)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.cases.resolve(), args.out.resolve())
    else:
        print(json.dumps(lookup(args.project, args.action, args.path, args.text, args.start, args.end),
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
