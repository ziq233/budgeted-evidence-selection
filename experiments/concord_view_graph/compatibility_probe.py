"""Preserve the original 11 Concord query cases as a five-arm comparison.

This is deterministic mechanism evidence, not new model accuracy or token use.
Stock Concord's safe omission is distinguished from stale/incomplete output.
Existing cases and original implementation files are imported without changes.
"""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.concord_query_refresh.probe import CASES
from experiments.concord_query_refresh.test_views import fixture, put
from experiments.concord_query_refresh.views import HotpotViews, ViewRegistry, prior
from .native import NativeViewRegistry


MODES = ("official_concord", "complete_recompute", "prior_dependency_refresh",
         "partition_incremental_flat", "partition_incremental_tree")
STATUSES = ("current_complete", "safe_omitted", "stale_or_incomplete", "rejected")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    commit, official_hashes = prior.base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name("native.py"),
               Path(__file__).with_name("core.py"), Path(__file__).with_name("backends.py"),
               prior.ROOT / "experiments/concord_query_refresh/probe.py",
               prior.ROOT / "experiments/concord_query_refresh/views.py"]
    hashes = {str(path.resolve()): digest(path) for path in sources}
    prior.save(output / "protocol.json", {
        "schema": "concord-view-graph-compatibility-v1", "official_commit": commit,
        "official_hashes": official_hashes, "implementation_hashes": hashes,
        "cases": CASES, "modes": MODES, "model_requests": 0, "paid_tokens": 0,
        "interpretation": "Original constructed 11 query-view cases, not task success or token savings.",
    })
    rows = []
    try:
        for case, tool, args, mutation in CASES:
            outputs = {}
            for mode in MODES:
                root = output / case / mode
                adapter, runtime, native = fixture(root, {
                    "a": ["1. Alder carries amber.", "2. Capacity is 12."],
                    "b": ["1. Birch carries cobalt."],
                })
                manager = None
                if mode in ("complete_recompute", "prior_dependency_refresh"):
                    manager = ViewRegistry(native, runtime, HotpotViews(adapter),
                        "replay_all" if mode == "complete_recompute" else "incremental")
                elif mode.startswith("partition_incremental_"):
                    manager = NativeViewRegistry(native, runtime, adapter,
                        dispatcher=mode.rsplit("_", 1)[1], verify_oracle=False)
                registry = manager if manager is not None else native
                row = {"case": case, "mode": mode, "tool": tool, "arguments": args}
                try:
                    result = registry.execute(tool, args)
                    document = runtime.new_document()
                    for block in result.all_blocks():
                        document.add_block(block)
                    messages = [{"role": "tool", "tool_call_id": "probe", "name": tool,
                                 "content": result.text}]
                    evidence = {"probe": tuple(block.id for block in result.all_blocks())}
                    initial = prior.OFFICIAL_PROJECT(messages, runtime=runtime,
                        document=document, tool_evidence=evidence)
                    if mutation:
                        put(root, mutation[0], mutation[1], runtime)
                    maintenance = manager.refresh() if manager is not None else None
                    sent = prior.OFFICIAL_PROJECT(messages, runtime=runtime,
                        document=document, tool_evidence=evidence)
                    fresh = HotpotViews(adapter).evaluate(tool, args)
                    content = sent[0]["content"]
                    status = ("current_complete" if content == fresh else
                              "safe_omitted" if not content else "stale_or_incomplete")
                    row.update(status=status, initial_messages=initial, sent_messages=sent,
                               independent_current_result=fresh, maintenance=maintenance)
                    outputs[mode] = (initial, sent, fresh)
                    if isinstance(manager, NativeViewRegistry):
                        row["engine_counts"] = dict(manager.engine.counters)
                        row["discovery_counts"] = dict(manager.backend.counters)
                except Exception as exc:
                    row.update(status="rejected", error_type=type(exc).__name__, error=str(exc))
                rows.append(row)
            if len(outputs) != len(MODES):
                raise AssertionError("A previously supported compatibility case was rejected: " + case)
            initial = outputs["official_concord"][0]
            if any(value[0] != initial for value in outputs.values()):
                raise AssertionError("Initial projections differ: " + case)
            expected = outputs["complete_recompute"][1]
            for mode in MODES[2:]:
                if outputs[mode][1] != expected:
                    raise AssertionError("Refresh result differs from complete recompute: " + case + "/" + mode)
            for mode in MODES[1:]:
                if outputs[mode][1][0]["content"] != outputs[mode][2]:
                    raise AssertionError("Maintained result differs from independent oracle: " + case + "/" + mode)
        for name, expected in hashes.items():
            if digest(Path(name)) != expected:
                raise AssertionError("Implementation changed during compatibility probe: " + name)
        arms = {mode: {status: sum(row["mode"] == mode and row["status"] == status for row in rows)
                       for status in STATUSES} for mode in MODES}
        prior.save(output / "results.json", rows)
        summary = {"status": "passed", "cases": len(CASES), "arms": arms,
            "initial_projections_identical": True, "all_refresh_outputs_match_complete_recompute": True,
            "all_refresh_outputs_match_independent_official_tool_oracle": True,
            "model_requests": 0, "paid_tokens": 0,
            "interpretation": "Constructed mechanism cases only. Safe omission is a supported Concord outcome, not stale reuse. Equal prompts do not establish token savings or new model accuracy."}
        prior.save(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        prior.save(output / "failure.json", {"status": "failed", "error_type": type(exc).__name__,
                                             "error": str(exc), "rows": rows})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output.resolve())
