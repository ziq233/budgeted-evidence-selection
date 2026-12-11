"""Offline audit of a complete 16-run notice-content ablation.

No API calls or collection. Writes content_analysis.json and content_costs.png/svg.
Incomplete/failed batches and unknown main usage are errors. Optional usage stays
null when unreported. Existing outputs are never overwritten or deleted.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.analyze_notice_policy import (
    aggregate, audit_trial, compare_summary, describe, equal, read, require, sha256,
)
from scripts.compare_brief_notice import COMMON_NOTICE
from scripts.compare_notice_policy import phase_metrics, usage_summary

MODES = ("baseline", "path_only", "path_hash", "legacy_full")
SEEDS = ("seed-1", "seed-2")
PATH_TEXT = "恢复检查：旧路径 index/events.sqlite3 不存在；索引现位于 volumes/session/events.sqlite3。"
HASH_TEXT = "索引内容的 SHA-256 与暂停点一致。"
LEGACY_TEXT = ("恢复检查：旧路径 index/events.sqlite3 不存在；同一索引现位于 volumes/session/events.sqlite3。"
               + HASH_TEXT + "query_errors.py 内容未变，其 --db 参数可指定索引路径。"
               "文件未变化时，可直接使用这些检查结果；新生成的结果仍按原任务核验。")
TEXTS = {"baseline": "", "path_only": PATH_TEXT, "path_hash": PATH_TEXT + HASH_TEXT, "legacy_full": LEGACY_TEXT}
PARTS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens", "reasoning_tokens")
CONTRASTS = (("path_hash", "path_only"), ("path_only", "baseline"), ("path_hash", "baseline"),
             ("legacy_full", "baseline"), ("path_only", "legacy_full"), ("path_hash", "legacy_full"))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def optional_describe(values):
    known = [value for value in values if value is not None]
    if len(known) == len(values):
        return {**describe(values), "unknown_observations": 0}
    return {**{key: None for key in ("sum", "mean", "median", "min", "max")},
            "values": values, "known_sum": sum(known) if known else None,
            "unknown_observations": len(values) - len(known)}


def audit_requests(folder, row, api):
    mode, target = row["mode"], folder / row["name"]
    notice_path = target / "notice.json"
    text = TEXTS[mode]
    equal(row["notice_injected"], mode != "baseline", "Notice injection")
    equal(row["notice_chars"], len(text), "Notice characters")
    if mode == "baseline":
        require(not notice_path.exists(), "Baseline unexpectedly ran detector")
        equal(row["detector_seconds"], 0, "Baseline detector time")
    else:
        notice = read(notice_path)
        equal(notice["text"], text, "Exact frozen text: " + row["name"])
        equal(notice["legacy_text"], LEGACY_TEXT, "Frozen legacy text")
        require(notice["injected"] is True and notice["variant"] == notice["policy"] == mode,
                "Wrong notice variant")
        equal(notice["seconds"], row["detector_seconds"], "Detector time")
        equal(notice["current_index"], "volumes/session/events.sqlite3", "Relocated index")
        require(notice["query_script_unchanged"] is True and notice["declares_db_option"] is True,
                "Missing detector verification")
        equal(notice["database_rows_read"], 0, "Detector read database records")
    messages = read(folder / row["seed"] / "checkpoint.json")["messages"]
    first = deepcopy(api[0]["request"])
    expected = {"role": "user", "content": COMMON_NOTICE + ("\n" + text if text else "")}
    equal(first["messages"], messages + [expected], "First history: " + row["name"])
    settings = {key: value for key, value in first.items() if key != "messages"}
    fixed = {"model": "qwen3.8-max-0902", "enable_thinking": True, "temperature": 0,
             "max_tokens": 8192, "stream": False, "parallel_tool_calls": False}
    for call in api:
        request = call["request"]
        for key, value in fixed.items():
            equal(request[key], value, "Fixed request setting: " + key)
        equal({key: value for key, value in request.items() if key != "messages"}, settings,
              "Request settings/tools changed")
        equal(request["messages"][:len(first["messages"])], first["messages"], "History prefix changed")
        if text:
            equal(sum(str(message.get("content", "")).count(text) for message in request["messages"]),
                  1, "Notice missing or duplicated")
    first["messages"][-1]["content"] = COMMON_NOTICE
    return first


def audit_row(folder, row):
    require(row["execution_status"] == "finished" and row["status"] == "success" and row["success"] is True,
            "Failed or incomplete trial: " + row["name"])
    require(row["usage"]["complete"] is True and not row["validation_errors"] and row["validation"]
            and all(value is True for value in row["validation"].values()), "Invalid trial: " + row["name"])
    audit_trial(folder, row)
    target = folder / row["name"]
    events = jsonl(target / "events.jsonl")
    start = max(i for i, event in enumerate(events) if event["kind"] == "segment_started")
    events = events[start:]
    equal(phase_metrics(events), row["phase"], "All raw phase metrics: " + row["name"])
    require(events[-1]["kind"] == "segment_ended", "Missing segment end")
    equal(events[-1]["segment"], row["segment"], "Raw segment")
    checkpoint = read(target / "checkpoint.json")
    require(checkpoint["status"] == row["segment"]["status"] == "finished", "Incomplete checkpoint")
    equal(checkpoint["segments"][-1], row["segment"], "Checkpoint segment")
    api = jsonl(target / "resume_api.jsonl")
    require(api and all("response" in call and "error" not in call for call in api), "Failed API attempt")
    usage = usage_summary(api, True)
    equal(usage, row["usage"], "Raw API usage: " + row["name"])
    equal(len(api), row["segment"]["model_calls"], "API call count")
    responses = [event for event in events if event["kind"] == "model_response"]
    equal(len(responses), len(api), "Runtime response count")
    for event, call in zip(responses, api):
        equal(event["response"], call["response"], "API/runtime response")
        require(type(call["seconds"]) in (int, float) and math.isfinite(call["seconds"])
                and call["seconds"] >= 0, "Invalid API duration")
    first_calls = row["phase"]["model_calls_to_first_query"]
    require(type(first_calls) is int and 1 <= first_calls <= len(api), "Invalid first query call count")
    # An empty phase has a known zero; omitted details in nonempty phases stay null.
    def phase_usage(calls):
        return usage_summary(calls, True) if calls else {key: 0 for key in ("total_tokens", *PARTS)}
    phases = {"total": usage, "through_first_query": phase_usage(api[:first_calls]),
              "after_first_query": phase_usage(api[first_calls:])}
    equal(phases["through_first_query"]["total_tokens"], row["phase"]["tokens_to_first_query"], "Before split")
    equal(phases["after_first_query"]["total_tokens"], row["phase"]["later_tokens"], "After split")
    detail = {"name": row["name"], "seed": row["seed"], "repeat": row["repeat"], "mode": row["mode"],
              "success": True, "total_tokens": usage["total_tokens"],
              "first_query_tokens": row["phase"]["tokens_to_first_query"], "later_tokens": row["phase"]["later_tokens"],
              "model_calls": len(api), "first_query_model_calls": first_calls, "later_model_calls": len(api) - first_calls,
              "total_seconds": row["segment"]["elapsed_seconds"], "first_query_seconds": row["phase"]["first_query_seconds"],
              "later_seconds": row["segment"]["elapsed_seconds"] - row["phase"]["first_query_seconds"],
              "api_seconds": sum(call["seconds"] for call in api), "detector_seconds": row["detector_seconds"],
              "first_prompt_tokens": api[0]["response"]["usage"]["prompt_tokens"],
              "token_parts": {phase: {key: values[key] for key in ("total_tokens", *PARTS)}
                              for phase, values in phases.items()}}
    for key in ("total_seconds", "first_query_seconds", "later_seconds", "detector_seconds"):
        require(type(detail[key]) in (int, float) and math.isfinite(detail[key]) and detail[key] >= 0,
                "Missing or invalid duration: " + key)
    return audit_requests(folder, row, api), detail


def aggregate_content(rows, details):
    return {**aggregate(rows),
            "token_parts": {phase: {key: optional_describe([r["token_parts"][phase][key] for r in details])
                                     for key in PARTS}
                            for phase in ("total", "through_first_query", "after_first_query")},
            "call_counts": {key: describe([r[key] for r in details])
                            for key in ("model_calls", "first_query_model_calls", "later_model_calls")},
            "later_seconds": describe([r["later_seconds"] for r in details]),
            "api_seconds": describe([r["api_seconds"] for r in details])}


def paired(details):
    indexed = {(r["seed"], r["repeat"], r["mode"]): r for r in details}
    comparisons = {}
    for treatment, reference in CONTRASTS:
        pairs = []
        for seed in SEEDS:
            for repeat in (1, 2):
                a, b = indexed[seed, repeat, reference], indexed[seed, repeat, treatment]
                metrics = ("total_tokens", "first_query_tokens", "later_tokens", "model_calls",
                           "total_seconds", "first_query_seconds", "later_seconds", "api_seconds")
                deltas = {key: b[key] - a[key] for key in metrics}
                for key in PARTS:
                    av, bv = a["token_parts"]["total"][key], b["token_parts"]["total"][key]
                    deltas[key] = bv - av if av is not None and bv is not None else None
                direct = b["first_prompt_tokens"] - a["first_prompt_tokens"]
                pairs.append({"seed": seed, "repeat": repeat, "reference": a["name"], "treatment": b["name"],
                              "deltas": deltas, "first_prompt_tokens_delta": direct,
                              "fixed_text_repeated_input_estimate_at_treatment_calls": direct * b["model_calls"],
                              "fixed_text_repeated_input_estimate_at_reference_calls": direct * a["model_calls"]})
        counts = {}
        for key in pairs[0]["deltas"]:
            values = [pair["deltas"][key] for pair in pairs]
            known = [value for value in values if value is not None]
            counts[key] = {"lower": sum(v < 0 for v in known), "equal": sum(v == 0 for v in known),
                           "higher": sum(v > 0 for v in known), "unknown": len(values) - len(known),
                           "sum_delta": sum(known) if len(known) == len(values) else None}
        ref_total = sum(indexed[seed, repeat, reference]["total_tokens"] for seed in SEEDS for repeat in (1, 2))
        comparisons[treatment + "_vs_" + reference] = {
            "primary": (treatment, reference) == CONTRASTS[0], "pairs": pairs, "counts": counts,
            "total_tokens_change_fraction": counts["total_tokens"]["sum_delta"] / ref_total,
            "first_prompt_tokens_delta": describe([pair["first_prompt_tokens_delta"] for pair in pairs])}
    for row in details:
        baseline = indexed[row["seed"], row["repeat"], "baseline"]
        direct = row["first_prompt_tokens"] - baseline["first_prompt_tokens"]
        row["notice_direct_input_tokens_vs_baseline"] = direct
        row["fixed_notice_repeated_input_estimate"] = direct * row["model_calls"]
    return comparisons


def make_plot(folder, details, groups):
    # Isolated writable cache, retained because this tool never deletes files.
    cache = tempfile.mkdtemp(prefix="agentip-content-plot-")
    os.environ["MPLCONFIGDIR"] = cache
    os.environ["XDG_CACHE_HOME"] = cache
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "savefig.facecolor": "white"})
    figure, axis = plt.subplots(figsize=(10.2, 6.1))
    before = [groups[mode]["first_query_tokens"]["mean"] / 1000 for mode in MODES]
    after = [groups[mode]["later_tokens"]["mean"] / 1000 for mode in MODES]
    colors = ("#316b9a", "#b6cce0")
    axis.bar(range(4), before, width=0.6, color=colors[0], edgecolor="white")
    axis.bar(range(4), after, bottom=before, width=0.6, color=colors[1], edgecolor="white")
    for index, mode in enumerate(MODES):
        observations = sorted((r for r in details if r["mode"] == mode), key=lambda r: (r["seed"], r["repeat"]))
        axis.scatter([index + offset for offset in (-0.18, -0.06, 0.06, 0.18)],
                     [r["total_tokens"] / 1000 for r in observations], color="#1e2935", s=39,
                     edgecolor="white", linewidth=0.7, zorder=4)
    axis.set_xticks(range(4), ("Baseline", "Path only", "Path + integrity", "Legacy full"))
    axis.set_ylim(0, max(r["total_tokens"] for r in details) / 1000 * 1.14)
    axis.set_ylabel("Returned API tokens per resumed run (thousands)")
    axis.set_title("Resume cost by notification content", fontsize=17, fontweight="bold", pad=22)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e6eaf0", linewidth=0.7)
    handles = [Patch(color=colors[0], label="Through first successful query"),
               Patch(color=colors[1], label="After first successful query"),
               Line2D([], [], marker="o", linestyle="none", color="#1e2935", label="Individual total")]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.095), ncol=3, frameon=False, fontsize=9)
    figure.text(0.5, 0.058, "Bars: means. Points: 2 checkpoints × 2 repeats per content; all indexes relocated.",
                ha="center", fontsize=9, color="#4c5967")
    figure.text(0.5, 0.025, "One task; descriptive comparisons only. Cached input and reasoning tokens are already included.",
                ha="center", fontsize=9, color="#4c5967")
    figure.tight_layout(rect=(0.02, 0.16, 0.99, 1))
    figure.savefig(folder / "content_costs.png", dpi=200)
    figure.savefig(folder / "content_costs.svg")
    plt.close(figure)


def analyze(folder):
    folder = folder.resolve()
    inputs = [folder / name for name in ("manifest.json", "results.json", "summary.json", "content_audit.json")]
    hashes = {path: sha256(path) for path in inputs}
    manifest, rows, summary, content_audit = [read(path) for path in inputs]
    require(manifest["stage"] == summary["stage"] == "formal" and manifest["study"] == "notice_content_ablation",
            "Only formal content ablation is accepted")
    require(manifest["execution_status"] == "finished", "Batch incomplete or failed; no partial analysis")
    require(manifest["model"]["model"] == "qwen3.8-max-0902" and manifest["model"]["enable_thinking"] is True,
            "Wrong frozen model settings")
    equal(manifest["modes"], list(MODES), "Frozen modes")
    equal(manifest["scenarios"], ["relocated"], "Relocated scenario only")
    equal(manifest["path_notice_template"], PATH_TEXT, "Frozen path text")
    equal(manifest["integrity_sentence"], HASH_TEXT, "Frozen integrity text")
    equal(summary["model"], manifest["model"], "Summary model")
    require(not summary["audit_errors"] and not content_audit["errors"] and "collector_error" not in content_audit,
            "Existing audit failed")
    require(content_audit["observed_first_requests_normalized_equal"] is True, "Stored request normalization failed")
    require(len(rows) == len(manifest["trials"]) == 16 and len({r["name"] for r in rows}) == 16, "Expected all 16 trials")
    grid = {(seed, "relocated", repeat, mode) for seed in SEEDS for repeat in (1, 2) for mode in MODES}
    equal({(r["seed"], r["scenario"], r["repeat"], r["mode"]) for r in rows}, grid, "Complete 16-trial grid")
    planned = {r["name"]: r for r in manifest["trials"]}
    equal(set(planned), {r["name"] for r in rows}, "Plan/result names")
    audits = {item["name"]: item for item in content_audit["trials"]}
    require(len(content_audit["trials"]) == 16 and set(audits) == set(planned), "Incomplete content audit")
    normalized, details = {seed: [] for seed in SEEDS}, []
    for row in rows:
        for key, value in planned[row["name"]].items():
            equal(row[key], value, "Manifest/result mismatch: " + key)
        for name in ("events.jsonl", "resume_api.jsonl", "checkpoint.json", "notice.json"):
            path = folder / row["name"] / name
            if name != "notice.json" or row["mode"] != "baseline":
                hashes[path] = sha256(path)
        request, detail = audit_row(folder, row)
        normalized[row["seed"]].append(request)
        details.append(detail)
        record = audits[row["name"]]
        require(record["audit_status"] == "verified" and record["execution_status"] == "finished", "Unverified content")
        equal(record["mode"], row["mode"], "Audit mode")
        equal(record["api_requests_observed"], detail["model_calls"], "Audit API calls")
        equal(record["notice_observed"], row["mode"] != "baseline", "Audit notice observation")
        if row["mode"] != "baseline":
            equal(record["text"], TEXTS[row["mode"]], "Audit actual text")
            equal(record["text_sha256"], hashlib.sha256(TEXTS[row["mode"]].encode()).hexdigest(), "Audit text hash")
    for seed, requests in normalized.items():
        require(len(requests) == 8 and all(request == requests[0] for request in requests),
                "First requests differ beyond exact notice text: " + seed)
    groups = {mode: aggregate_content([r for r in rows if r["mode"] == mode],
                                      [r for r in details if r["mode"] == mode]) for mode in MODES}
    for mode in MODES:
        compare_summary(groups[mode], summary["groups"]["relocated"][mode], mode)
    overall = aggregate_content(rows, details)
    compare_summary(overall, summary["overall"], "overall")
    equal(set(manifest["seeds"]), set(SEEDS), "Two planned seeds")
    equal(set(summary["seeds"]), set(SEEDS), "Two summarized seeds")
    seed_usage = {}
    for seed in SEEDS:
        require(manifest["seeds"][seed]["execution_status"] == "ready", "Incomplete seed")
        seed_api, checkpoint = folder / (seed + "_api.jsonl"), folder / seed / "checkpoint.json"
        hashes.update({path: sha256(path) for path in (seed_api, checkpoint)})
        seed_usage[seed] = usage_summary(jsonl(seed_api), True)
        require(seed_usage[seed]["complete"] is True, "Unknown seed usage")
        equal(seed_usage[seed], summary["seeds"][seed]["usage"], "Seed summary usage")
        equal(sha256(checkpoint), manifest["seeds"][seed]["checkpoint_sha256"], "Seed checkpoint hash")
    seed_tokens = sum(item["total_tokens"] for item in seed_usage.values())
    all_tokens = seed_tokens + overall["total_tokens"]["sum"]
    equal(all_tokens, summary["known_returned_tokens"], "Whole-batch token accounting")
    comparisons = paired(details)
    strata = {seed: {mode: aggregate_content([r for r in rows if r["seed"] == seed and r["mode"] == mode],
                                            [r for r in details if r["seed"] == seed and r["mode"] == mode])
                     for mode in MODES} for seed in SEEDS}
    result = {"study": "notice_content_ablation", "model": manifest["model"],
              "scope": "One relocated-index log task, two new checkpoints, two repeats per content",
              "analysis_source_sha256": sha256(Path(__file__)),
              "raw_sha256": {str(path.relative_to(folder)): value for path, value in hashes.items()},
              "summary_and_raw_audit_passed": True, "all_first_requests_normalized_equal_within_seed": True,
              "actual_notice_texts": TEXTS, "primary_contrast": "path_hash_vs_path_only",
              "overall": overall, "groups": groups, "trials": details, "seed_strata": strata,
              "paired_comparisons": comparisons, "seed_usage": seed_usage, "seed_tokens": seed_tokens,
              "all_returned_tokens": all_tokens, "interpretation_limits": [
                  "Descriptive analysis only; no significance claim or generalization across tasks.",
                  "Four observations per group share two histories of one task, not four independent tasks.",
                  "Paired seed/repeat labels do not match model randomness or service state.",
                  "Direct notice input is the raw first-response prompt_tokens difference after exact request normalization.",
                  "Difference times actual calls estimates repeated fixed-text input only, not causal behavior change or total savings.",
                  "Only path_hash/path_only isolates the integrity sentence; legacy_full also changes script and verification advice.",
                  "After-query tokens include necessary task verification and cannot all be called waste.",
                  "Cached input and reasoning are subsets already included in input/output totals.",
                  "Unknown optional usage remains null; returned tokens are not billing cost or remaining quota.",
                  "Resume time includes the detector; environment preparation remains outside resume timing."]}
    for path, value in hashes.items():
        equal(sha256(path), value, "Raw evidence changed: " + str(path.relative_to(folder)))
    for name in ("content_analysis.json", "content_costs.png", "content_costs.svg"):
        require(not (folder / name).exists(), "Output exists; refusing overwrite: " + name)
    make_plot(folder, details, groups)
    with (folder / "content_analysis.json").open("x") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"groups": {mode: {"successes": groups[mode]["successes"],
                                        "total_tokens": groups[mode]["total_tokens"]["sum"],
                                        "first_query_tokens": groups[mode]["first_query_tokens"]["sum"],
                                        "later_tokens": groups[mode]["later_tokens"]["sum"]} for mode in MODES},
                      "primary_total_token_counts": comparisons["path_hash_vs_path_only"]["counts"]["total_tokens"],
                      "seed_tokens": seed_tokens, "all_returned_tokens": all_tokens}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
