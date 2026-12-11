"""Read-only descriptive audit and static plot for one completed formal batch.

No model calls, collection, significance testing, or raw-evidence modification.
Writes only descriptive_analysis.json and phase_costs.png/svg in the input folder.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

SCENARIOS = ("same", "relocated")
MODES = ("baseline", "always", "on_change")
LABELS = {"baseline": "Baseline", "always": "Always notify", "on_change": "Notify on change"}


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    if isinstance(actual, float) or isinstance(expected, float):
        require(isinstance(actual, (int, float)) and isinstance(expected, (int, float))
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-9), label)
    else:
        require(actual == expected, label)


def describe(values):
    return {"sum": sum(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values), "values": values}


def aggregate(rows):
    return {"trials": len(rows), "successes": sum(row["success"] for row in rows),
            "total_tokens": describe([r["usage"]["total_tokens"] for r in rows]),
            "first_query_tokens": describe([r["phase"]["tokens_to_first_query"] for r in rows]),
            "later_tokens": describe([r["phase"]["later_tokens"] for r in rows]),
            "total_seconds": describe([r["segment"]["elapsed_seconds"] for r in rows]),
            "first_query_seconds": describe([r["phase"]["first_query_seconds"] for r in rows]),
            "detector_seconds": describe([r["detector_seconds"] for r in rows]),
            "model_calls": sum(r["segment"]["model_calls"] for r in rows),
            "tool_errors": sum(r["phase"]["tool_errors"] for r in rows),
            "pre_query_checks": sum(len(r["phase"]["pre_query_checks"]) for r in rows),
            "post_query_checks": sum(len(r["phase"]["post_query_checks"]) for r in rows),
            "repeat_queries": sum(r["phase"]["repeat_queries"] for r in rows)}


def audit_trial(folder, row):
    """Rebuild phases from raw events, then compare them with the stored row."""
    target = folder / row["name"]
    events_path, api_path = target / "events.jsonl", target / "resume_api.jsonl"
    equal(sha256(events_path), row["events_sha256"], "Raw events changed: " + row["name"])
    equal(sha256(api_path), row["api_sha256"], "Raw API record changed: " + row["name"])
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    start = max(i for i, event in enumerate(events) if event["kind"] == "segment_started")
    require(events[start].get("mode") == "baseline", "Unexpected resumed runtime mode")
    total, first, first_seconds, pre, post, repeats, failures = 0, None, None, 0, 0, 0, 0
    for event in events[start:]:
        if event["kind"] == "model_response":
            token_count = event["usage"]["total_tokens"]
            require(type(token_count) is int and token_count >= 0, "Unknown or invalid token usage")
            total += token_count
        if event["kind"] != "tool_result":
            continue
        output = event["result"]
        failures += int(not output["ok"])
        argv = output.get("executed_argv", [])
        query = (len(argv) >= 2 and Path(argv[0]).name.startswith("python")
                 and Path(argv[1]).name == "query_errors.py" and "--help" not in argv and "-h" not in argv)
        success = False
        if query and output["ok"]:
            try:
                confirmation = json.loads(output.get("stdout", ""))
            except json.JSONDecodeError:
                confirmation = None
            success = isinstance(confirmation, dict) and confirmation.get("output") == "incident_summary.json"
        if not query:
            if first is None:
                pre += 1
            else:
                post += 1
        if success:
            if first is None:
                first, first_seconds = total, event["segment_elapsed_seconds"]
            else:
                repeats += 1
    require(first is not None, "No first successful query in raw evidence: " + row["name"])
    expected = {"event_total_tokens": total, "tokens_to_first_query": first,
                "later_tokens": total - first, "first_query_seconds": first_seconds,
                "repeat_queries": repeats, "tool_errors": failures}
    for key, value in expected.items():
        equal(row["phase"][key], value, row["name"] + "/phase/" + key)
    equal(row["usage"]["total_tokens"], total, row["name"] + "/usage")
    equal(len(row["phase"]["pre_query_checks"]), pre, row["name"] + "/pre checks")
    equal(len(row["phase"]["post_query_checks"]), post, row["name"] + "/post checks")
    with api_path.open() as handle:
        first_request = json.loads(handle.readline())["request"]
    return first_request


def compare_summary(group, stored, label):
    comparisons = {"planned": group["trials"], "started": group["trials"], "successful": group["successes"],
                   "failed": group["trials"] - group["successes"], "unstarted": 0,
                   "total_tokens": group["total_tokens"]["sum"], "known_returned_tokens": group["total_tokens"]["sum"],
                   "tokens_to_first_query": group["first_query_tokens"]["sum"],
                   "later_tokens": group["later_tokens"]["sum"],
                   "mean_total_seconds": group["total_seconds"]["mean"],
                   "mean_first_query_seconds": group["first_query_seconds"]["mean"],
                   "detector_seconds": group["detector_seconds"]["sum"],
                   "queries_completed": group["trials"], "unknown_usage_requests": 0}
    comparisons.update({key: group[key] for key in ("model_calls", "tool_errors", "pre_query_checks",
                                                  "post_query_checks", "repeat_queries")})
    for key, value in comparisons.items():
        equal(stored[key], value, label + "/summary/" + key)


def paired(rows, requests):
    indexed = {(r["seed"], r["scenario"], r["repeat"], r["mode"]): r for r in rows}
    results = {}
    for scenario in SCENARIOS:
        results[scenario] = {}
        for treatment, reference in (("always", "baseline"), ("on_change", "baseline"), ("on_change", "always")):
            pairs = []
            for seed, repeat in sorted({(r["seed"], r["repeat"]) for r in rows}):
                a, b = indexed[seed, scenario, repeat, reference], indexed[seed, scenario, repeat, treatment]
                pairs.append({"seed": seed, "repeat": repeat, "reference": a["name"], "treatment": b["name"],
                    "identical_first_request": requests[a["name"]] == requests[b["name"]],
                    "total_tokens_delta": b["usage"]["total_tokens"] - a["usage"]["total_tokens"],
                    "first_query_tokens_delta": b["phase"]["tokens_to_first_query"] - a["phase"]["tokens_to_first_query"],
                    "later_tokens_delta": b["phase"]["later_tokens"] - a["phase"]["later_tokens"],
                    "total_seconds_delta": b["segment"]["elapsed_seconds"] - a["segment"]["elapsed_seconds"],
                    "first_query_seconds_delta": b["phase"]["first_query_seconds"] - a["phase"]["first_query_seconds"]})
            counts = {}
            for metric in ("total_tokens", "first_query_tokens", "later_tokens", "total_seconds", "first_query_seconds"):
                deltas = [p[metric + "_delta"] for p in pairs]
                counts[metric] = {"lower": sum(v < 0 for v in deltas), "equal": sum(v == 0 for v in deltas),
                                  "higher": sum(v > 0 for v in deltas), "sum_delta": sum(deltas)}
            results[scenario][treatment + "_vs_" + reference] = {"pairs": pairs, "counts": counts}
        expected = "on_change_vs_baseline" if scenario == "same" else "on_change_vs_always"
        require(all(p["identical_first_request"] for p in results[scenario][expected]["pairs"]),
                "Expected identical first requests are different: " + scenario)
    return results


def make_plot(folder, rows, groups):
    # Explicit writable cache for the plotting library; no user settings are read or changed.
    with tempfile.TemporaryDirectory(prefix="agentip-plot-cache-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        os.environ["XDG_CACHE_HOME"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "svg.fonttype": "none", "savefig.facecolor": "white"})
        figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)
        colors = ("#316b9a", "#b6cce0")
        for axis, scenario, title in zip(axes, SCENARIOS, ("Index path unchanged", "Index relocated")):
            before = [groups[scenario][mode]["first_query_tokens"]["mean"] / 1000 for mode in MODES]
            after = [groups[scenario][mode]["later_tokens"]["mean"] / 1000 for mode in MODES]
            axis.bar(range(3), before, width=0.60, color=colors[0], edgecolor="white", linewidth=0.8)
            axis.bar(range(3), after, bottom=before, width=0.60, color=colors[1], edgecolor="white", linewidth=0.8)
            for index, mode in enumerate(MODES):
                observations = sorted([r for r in rows if r["scenario"] == scenario and r["mode"] == mode],
                                      key=lambda r: (r["seed"], r["repeat"]))
                x = [index + offset for offset in (-0.18, -0.06, 0.06, 0.18)]
                y = [r["usage"]["total_tokens"] / 1000 for r in observations]
                axis.scatter(x, y, s=34, color="#1e2935", edgecolor="white", linewidth=0.65, zorder=4)
            axis.set_title(title, fontweight="bold", pad=14)
            axis.set_xticks(range(3), [LABELS[mode] for mode in MODES])
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#e6eaf0", linewidth=0.7)
        upper = max(row["usage"]["total_tokens"] for row in rows) / 1000 * 1.12
        # Set the shared limit after both panels so every individual point remains visible.
        axes[0].set_ylim(0, upper)
        axes[0].set_ylabel("Returned API tokens per resumed run (thousands)")
        figure.suptitle("Resume cost by notification policy", fontsize=16, fontweight="bold", y=0.98)
        handles = [Patch(color=colors[0], label="Through first successful query"),
                   Patch(color=colors[1], label="After first successful query"),
                   Line2D([], [], marker="o", linestyle="none", color="#1e2935", label="Individual total (4 runs)")]
        figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.115), ncol=3, frameon=False)
        figure.text(0.5, 0.055, "Bars: arithmetic means. Points: 2 checkpoints × 2 repeats; one task, not 4 independent tasks.",
                    ha="center", fontsize=9, color="#4c5967")
        figure.text(0.5, 0.025, "Identical first inputs: unchanged Baseline / On change; relocated Always / On change. Differences include run variability.",
                    ha="center", fontsize=8.5, color="#4c5967")
        figure.tight_layout(rect=(0.02, 0.19, 0.99, 0.93))
        figure.savefig(folder / "phase_costs.png", dpi=200)
        figure.savefig(folder / "phase_costs.svg")
        plt.close(figure)


def analyze(folder):
    folder = folder.resolve()
    raw_paths = [folder / name for name in ("manifest.json", "results.json", "summary.json")]
    initial_hashes = {p.name: sha256(p) for p in raw_paths}
    manifest, rows, summary = [read(p) for p in raw_paths]
    require(manifest["stage"] == summary["stage"] == "formal", "Only a formal batch is accepted")
    require(manifest["execution_status"] == "finished", "Batch is not finished")
    require(len(rows) == len(manifest["trials"]) == 24, "Expected all 24 resumed trials")
    require(not summary["audit_errors"], "Existing collection reported audit errors")
    require({r["name"] for r in rows} == {r["name"] for r in manifest["trials"]}, "Planned trial names differ")
    require(len({r["seed"] for r in rows}) == 2, "Expected two checkpoints")
    require({(r["scenario"], r["mode"]) for r in rows} == {(s, m) for s in SCENARIOS for m in MODES}, "Invalid group grid")
    requests = {}
    for row in rows:
        require(row["execution_status"] == "finished" and row["usage"]["complete"], "Incomplete trial: " + row["name"])
        require(all(row["phase"].get(k) is not None for k in
                    ("tokens_to_first_query", "later_tokens", "first_query_seconds")), "Missing phase data")
        require(row["detector_seconds"] is not None, "Missing detector timing")
        requests[row["name"]] = audit_trial(folder, row)
    groups = {s: {m: aggregate([r for r in rows if r["scenario"] == s and r["mode"] == m]) for m in MODES} for s in SCENARIOS}
    for scenario in SCENARIOS:
        for mode in MODES:
            require(groups[scenario][mode]["trials"] == 4, "Each group must have four observations")
            compare_summary(groups[scenario][mode], summary["groups"][scenario][mode], scenario + "/" + mode)
    overall = aggregate(rows)
    compare_summary(overall, summary["overall"], "overall")
    seed_tokens = sum(seed["usage"]["total_tokens"] for seed in summary["seeds"].values())
    equal(seed_tokens + overall["total_tokens"]["sum"], summary["known_returned_tokens"], "Batch token accounting")
    strata = {seed: {s: {m: aggregate([r for r in rows if r["seed"] == seed and r["scenario"] == s and r["mode"] == m])
                        for m in MODES} for s in SCENARIOS} for seed in sorted({r["seed"] for r in rows})}
    result = {"model": manifest["model"], "stage": "formal", "scope": "One log task, two independently generated checkpoints, two repeats per policy/scenario/checkpoint",
              "raw_sha256": initial_hashes, "analysis_source_sha256": sha256(Path(__file__)),
              "summary_and_raw_event_audit_passed": True, "overall": overall, "groups": groups,
              "seed_strata": strata, "paired_comparisons": paired(rows, requests),
              "seed_tokens": seed_tokens, "all_returned_tokens": seed_tokens + overall["total_tokens"]["sum"],
              "interpretation_limits": ["Descriptive analysis only; no significance tests or population inference.",
                  "Four observations per group share two checkpoints of one task; they are not four independent tasks.",
                  "Unchanged-path baseline/on_change first requests are identical; relocated always/on_change first requests are identical.",
                  "Differences between these identical-input policies include model/service run variability, and are not a notification-text effect.",
                  "Returned token counts include notice tokens carried in later context; they are not billing cost or remaining quota."]}
    for path in raw_paths:
        equal(sha256(path), initial_hashes[path.name], "Raw input changed during analysis")
    for name in ("descriptive_analysis.json", "phase_costs.png", "phase_costs.svg"):
        require(not (folder / name).exists(), "Output already exists; refusing to overwrite: " + name)
    make_plot(folder, rows, groups)
    (folder / "descriptive_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"groups": {s: {m: {"total_tokens": groups[s][m]["total_tokens"]["sum"],
                                         "first_query_tokens": groups[s][m]["first_query_tokens"]["sum"],
                                         "later_tokens": groups[s][m]["later_tokens"]["sum"]} for m in MODES} for s in SCENARIOS},
                      "all_returned_tokens": result["all_returned_tokens"], "folder": str(folder)}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
