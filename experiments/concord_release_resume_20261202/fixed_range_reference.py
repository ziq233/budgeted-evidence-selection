"""Post hoc offline reference: repeat the exact historical read arguments on v2."""

import argparse
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs" / "concord-release-resume-20261202"
OUTPUT = RUN / "fixed-range-reference.json"


def repeat_reads(current_root, old_reads):
    """Only the historical path and inclusive bounds enter a read; every result remains visible."""
    returned = []
    visible = set()
    for old in old_reads:
        path, start, end = old["path"], old["start"], old["end"]
        source = (current_root / path).resolve(strict=True)
        if not source.is_relative_to(current_root):
            raise ValueError(f"Path outside current release: {path}")
        text = source.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"Historical range outside current file: {path}:{start}-{end}")
        body = "".join(lines[start - 1:end])
        result = f"{path} [lines {start}-{end}]\n{body}"
        returned.append({"path": path, "start": start, "end": end,
                         "file_read_utf8_bytes": len(text.encode("utf-8")),
                         "tool_result_utf8_bytes": len(result.encode("utf-8"))})
        visible.update((path, line) for line in range(start, end + 1))
    return returned, visible


def score(required_spans, visible):
    required = {(span["path"], n) for span in required_spans
                for n in range(span["start"], span["end"] + 1)}
    if not required:
        raise ValueError("Expected annotated current evidence")
    return {"required_current_lines": len(required),
            "required_current_lines_visible": len(required & visible),
            "all_required_current_lines_visible": required <= visible}


def evaluate():
    manifest = json.loads((RUN / "replay" / "manifest.json").read_text(encoding="utf-8"))
    totals = Counter(questions=0, covered_questions=0, file_reads=0, file_read_utf8_bytes=0,
                     tool_result_utf8_bytes=0)
    rows = []
    for project, key in manifest["cases"]:
        directory = HERE / "cases" / project
        cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
        case, = [c for c in cases if c["id"] == key]
        reads, visible = repeat_reads((directory / "new").resolve(strict=True), case["old_reads"])
        coverage = score(case["new_evidence"], visible)
        totals.update(questions=1, covered_questions=int(coverage["all_required_current_lines_visible"]),
                      file_reads=len(reads), file_read_utf8_bytes=sum(a["file_read_utf8_bytes"] for a in reads),
                      tool_result_utf8_bytes=sum(a["tool_result_utf8_bytes"] for a in reads))
        rows.append({"project": project, "id": key, "reads": reads, "coverage": coverage})
    return {"design": "Post hoc offline fixed-range reread. Each old read is repeated once on the current snapshot. "
                      "No lookup into the diff, no hashing or relocation, no model. All resulting excerpts are "
                      "simultaneously visible. Gold spans are consulted only after generating the reads.",
            "cost_units": "One full-file read_text per historical read, UTF-8 text bytes with multiplicity. Tool "
                          "return bytes include source/line header and excerpt, excluding chat wrappers.",
            "totals": dict(totals), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Recompute and compare bytes with saved output")
    args = parser.parse_args()
    result = evaluate()
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.verify:
        if args.output.read_bytes() != encoded:
            raise ValueError(f"Recomputed result differs: {args.output}")
    else:
        with args.output.open("xb") as stream:
            stream.write(encoded)
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
