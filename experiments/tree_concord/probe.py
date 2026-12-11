"""Offline comparison against the pinned, unmodified Concord runtime.

Run: python3 -B -m experiments.tree_concord.probe --output NEW_DIRECTORY
No model/API client is imported. All edits occur in the new run directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from .fixtures import cases
from .structure import SelectionError, Structure

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "reproductions/concord-20261011"
sys.path.insert(0, str(UPSTREAM / "upstream/src"))
from block_context import BlockContextRuntime


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def verify_upstream():
    manifest = json.loads((UPSTREAM / "fetch-manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if digest((UPSTREAM / "upstream" / name).read_bytes()) != expected["sha256"]:
            raise RuntimeError(f"Pinned upstream file changed: {name}")
    return {"commit": manifest["commit"], "verified_files": len(manifest["files"])}


def structured(case, method):
    try:
        old = Structure(case["before"])
        anchor = old.capture(*case["old_span"])
        new = Structure(case["after"])
        selection = new.select(anchor, method)
        payload = json.dumps({"role": "tool", "tool_call_id": "probe",
                              "content": selection.text}, ensure_ascii=False, sort_keys=True)
        return {"status": "selected", "selection": asdict(selection),
                "selector": anchor, "payload_sha256": digest(payload.encode()),
                "payload_utf8_bytes": len(payload.encode()),
                "parsed_definition_nodes": old.node_count + new.node_count,
                "source_utf8_bytes": len(case["before"].encode()) + len(case["after"].encode())}
    except (SelectionError, SyntaxError) as exc:
        # This is an explicit diagnostic outcome, not a replacement result or retry.
        return {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}


def original(case, folder, context_window):
    folder.mkdir(parents=True)
    source = folder / "sample.py"
    source.write_text(case["before"])
    runtime = BlockContextRuntime(folder, locator_context_lines=context_window)
    block = runtime.read_file("sample.py", span=tuple(case["old_span"]))
    source.write_text(case["after"])
    current = runtime.validate_before_use(block.id)
    ref = current.source_set[0]
    result = {"status": current.state.value, "reason": current.stale_reason,
              "text": current.content,
              "span": [ref.span.start_line, ref.span.end_line]}
    document = runtime.new_document().add_block(current)
    result["render_safe"] = document.render_safe().text
    return result


def classify(result, case, method):
    if case["expected_span"] is None:
        accepted = result["status"] == ("valid" if method == "concord" else "selected")
        return "accepted_outside_selector_contract" if accepted else "explicit_rejection"
    expected = case["expected_span"]
    expected_text = "".join(case["after"].splitlines(keepends=True)[expected[0]-1:expected[1]])
    if method == "concord":
        if result["status"] != "valid":
            return "unresolved"
        actual, actual_span = result["text"], result["span"]
    else:
        if result["status"] != "selected":
            return "unresolved"
        selection = result["selection"]
        actual, actual_span = selection["text"], [selection["start"], selection["end"]]
    return "exact_selection" if actual == expected_text and actual_span == expected else "different_selection"


def run(output):
    upstream = verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    fixture_rows = cases()
    save(output / "fixtures.json", fixture_rows)
    save(output / "protocol.json", {
        "stage": "deterministic mechanism screen, not end-to-end evaluation",
        "contract": "current complete Python definition at unchanged same-file lexical path",
        "concord": "stock BlockContextRuntime.read_file + validate_before_use, default context 3",
        "sensitivity_context_windows": [0, 1, 3, 5],
        "primary_population": "supported cases only; rejects and unsupported cases reported separately",
        "primary_metric": "exact current text AND line span, compared to hand-specified fixture ranges",
        "controls": ["flat qualified-name index", "hierarchical lexical scope index"],
        "no_token_estimation": True,
        "no_claim_of_semantic_identity_or_derived_validity": True,
        "upstream": upstream,
        "source_sha256": {p.name: digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")},
    })
    rows = []
    for case in fixture_rows:
        row = {"name": case["name"], "category": case["category"],
               "expected_span": case["expected_span"], "methods": {}, "concord_sensitivity": {}}
        for window in [0, 1, 3, 5]:
            result = original(case, output / "cases" / case["name"] / f"concord-{window}", window)
            result["outcome"] = classify(result, case, "concord")
            row["concord_sensitivity"][str(window)] = result
        row["methods"]["concord"] = row["concord_sensitivity"]["3"]
        for method in ["flat", "tree"]:
            result = structured(case, method)
            result["outcome"] = classify(result, case, method)
            row["methods"][method] = result
        row["flat_tree_identical"] = row["methods"]["flat"] == row["methods"]["tree"]
        rows.append(row)
    primary = [r for r in rows if r["category"] == "supported"]
    summary = {
        "status": "completed", "fixture_count": len(rows), "supported_count": len(primary),
        "model_calls": 0, "provider_tokens": 0, "measured_token_saving": None,
        "supported_outcomes": {m: dict(Counter(r["methods"][m]["outcome"] for r in primary))
                               for m in ["concord", "flat", "tree"]},
        "sensitivity_supported_outcomes": {str(w): dict(Counter(r["concord_sensitivity"][str(w)]["outcome"] for r in primary))
                                          for w in [0, 1, 3, 5]},
        "boundary_outcomes": {m: dict(Counter(r["methods"][m]["outcome"] for r in rows if r["category"] != "supported"))
                              for m in ["concord", "flat", "tree"]},
        "flat_tree_identical_cases": sum(r["flat_tree_identical"] for r in rows),
        "upstream_after": verify_upstream(),
        "limitations": [
            "Hand-crafted development fixtures, not independent tasks or real-commit sampling.",
            "The symbol selectors add a stronger contract than Concord's raw text-span observations.",
            "Different selection is not evidence of a wrong downstream model answer.",
            "Flat and tree use the same AST and exact same projected payload; tree adds no prompt reduction here.",
            "All source text is parsed; no filesystem scan or Merkle maintenance cost reduction was measured.",
            "Rejects do not count as completed tasks or zero-token successful recovery.",
            "No rename inference, cross-file moves, partial spans, control-flow definitions, or semantic dependencies.",
            "The core runtime is tested, not the Hotpot race controller's known-patch repair path.",
        ],
    }
    save(output / "results.json", rows)
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
