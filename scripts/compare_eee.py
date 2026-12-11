"""Prepare fixed paired trials and independently verify their artifacts. No model calls."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import html
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import fork_run, timestamp


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(name, seed):
    runs = ROOT / "runs"
    seed_folder = runs / seed
    state = read(seed_folder / "checkpoint.json")
    if state["status"] != "paused" or "eee_checkpoint" not in state:
        raise ValueError("实验种子必须处于暂停状态，并有 3E 记录")
    if set(state["eee_checkpoint"]["plan"]["steps"]) != {"clean_sales.py", "summarize_sales.py"}:
        raise ValueError("暂停历史必须覆盖本实验的两个脚本")
    config = load_config()
    folder = runs / name
    folder.mkdir(exist_ok=False)
    manifest = {"created_at": timestamp(), "seed": seed, "model": config.public_model(),
                "max_rounds": config.max_rounds, "repeats": 2, "environment": "a -> b",
                "seed_checkpoint_sha256": digest(seed_folder / "checkpoint.json"),
                "shared_capture_seconds": state["eee_checkpoint"]["duration_seconds"],
                "source_sha256": {str(p.relative_to(ROOT)): digest(p)
                                  for base in ("agentip", "examples/continuation")
                                  for p in sorted((ROOT / base).rglob("*")) if p.suffix in (".py", ".md")},
                "trials": []}
    for scenario in ("same", "changed"):
        for repeat in (1, 2):
            order = ("baseline", "eee") if repeat == 1 else ("eee", "baseline")
            for mode in order:
                run = f"{name.removeprefix('comparison-')}-{scenario}-{repeat}-{mode}"
                fork_run(runs, seed, run)
                workspace = runs / run / "workspace"
                if scenario == "changed":
                    with (workspace / "sales.csv").open("a") as handle:
                        handle.write("2026-03-22,notebook,2,20.00\n")
                files = {p.name: digest(p) for p in workspace.iterdir() if p.is_file()}
                manifest["trials"].append({"scenario": scenario, "repeat": repeat, "mode": mode,
                                           "run": run, "initial_sha256": files})
    save(folder / "manifest.json", manifest)
    for trial in manifest["trials"]:
        print(f".venv-a/bin/python -m agentip resume --run {trial['run']} --env b --mode {trial['mode']}")


def expected(source):
    rows, monthly = [], {}
    with source.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                quantity, price = Decimal(row["quantity"]), Decimal(row["unit_price"])
            except InvalidOperation:
                continue
            if quantity.is_finite() and price.is_finite() and quantity > 0 and price >= 0:
                amount = (quantity * price).quantize(Decimal("0.01"))
                rows.append({**row, "amount": str(amount)})
                monthly[row["date"][:7]] = monthly.get(row["date"][:7], Decimal(0)) + amount
    summary = {"valid_rows": len(rows), "monthly": {k: str(v) for k, v in sorted(monthly.items())},
               "total": str(sum(monthly.values(), Decimal(0)))}
    return rows, summary


def collect(name):
    folder = ROOT / "runs" / name
    manifest = read(folder / "manifest.json")
    for path, wanted in manifest["source_sha256"].items():
        if digest(ROOT / path) != wanted:
            raise ValueError("实验期间源码变化: " + path)
    seed_folder = ROOT / "runs" / manifest["seed"]
    if digest(seed_folder / "checkpoint.json") != manifest["seed_checkpoint_sha256"]:
        raise ValueError("共享暂停点发生变化")
    results = []
    for trial in manifest["trials"]:
        run = ROOT / "runs" / trial["run"]
        workspace = run / "workspace"
        state = read(run / "checkpoint.json")
        segment = state["segments"][-1]
        if segment["mode"] != trial["mode"] or state["status"] in ("running", "paused", "created"):
            raise ValueError("实验尚未完成: " + trial["run"])
        all_events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
        start = max(i for i, event in enumerate(all_events) if event["kind"] == "segment_started")
        events = all_events[start:]
        responses = [e for e in events if e["kind"] == "model_response"]
        usages = [e["usage"] for e in responses]
        if len(responses) != segment["model_calls"] or any(u is None for u in usages):
            usage = None  # Explicitly unavailable; never invent zero tokens for failed requests.
        else:
            usage = {key: sum(u[key] for u in usages) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
            cached = [u.get("prompt_tokens_details", {}).get("cached_tokens") for u in usages]
            usage["cached_prompt_tokens"] = sum(cached) if all(v is not None for v in cached) else None
        original = seed_folder / "workspace" / "sales.csv"
        # Expected output comes from fixed experiment input, independent of anything the agent changed.
        raw = original.read_text() + ("2026-03-22,notebook,2,20.00\n" if trial["scenario"] == "changed" else "")
        expected_file = folder / (trial["scenario"] + "-expected-input.csv")
        if not expected_file.exists():
            expected_file.write_text(raw)
        elif expected_file.read_text() != raw:
            raise ValueError("核验输入不一致")
        rows, wanted = expected(expected_file)
        checks = {"input_preserved": digest(workspace / "sales.csv") == trial["initial_sha256"]["sales.csv"],
                  "scripts_preserved": all(digest(workspace / p) == trial["initial_sha256"][p]
                                           for p in ("clean_sales.py", "summarize_sales.py")),
                  "cleaned_correct": False, "summary_correct": False, "html_correct": False}
        if (workspace / "cleaned.csv").is_file():
            with (workspace / "cleaned.csv").open(newline="") as handle:
                checks["cleaned_correct"] = list(csv.DictReader(handle)) == rows
        if (workspace / "summary.json").is_file():
            checks["summary_correct"] = read(workspace / "summary.json") == wanted
        if (workspace / "report.html").is_file():
            report = (workspace / "report.html").read_text()
            cells = [html.unescape(cell) for cell in re.findall(r"<td>(.*?)</td>", report)]
            checks["html_correct"] = cells == [v for pair in wanted["monthly"].items() for v in pair] and f"合计：{wanted['total']}" in report
        trace = []
        for event in events:
            if event["kind"] == "tool_result":
                call, result = event["call"], event["result"]
                args = json.loads(call["function"]["arguments"])
                trace.append({"tool": call["function"]["name"], "ok": result["ok"], "argv": args.get("argv"),
                              "path": args.get("path"), "executed_argv": result.get("executed_argv")})
        checks["uses_target_python"] = all(t["executed_argv"][0] == str(ROOT / ".venv-b/bin/python")
                                          for t in trace if t["executed_argv"] and "python" in Path(t["executed_argv"][0]).name)
        results.append({**trial, "segment": segment, "usage": usage, "expected": wanted,
                        "validation": checks, "full_task_success": state["status"] == "finished" and all(checks.values()),
                        "trace": trace, "eee": [e for e in events if e["kind"] == "eee_check"],
                        "errors": [e for e in events if e["kind"] == "error"],
                        "events_sha256": digest(run / "events.jsonl")})
    result = {"created_at": timestamp(), "scope": "resumed segments only; all planned trials retained", "results": results}
    save(folder / "results.json", result)
    for item in results:
        tokens = item["usage"]["total_tokens"] if item["usage"] else "unknown"
        print(item["run"], "success=" + str(item["full_task_success"]), "tokens=" + str(tokens),
              "calls=" + str(item["segment"]["model_calls"]), "seconds=" + str(round(item["segment"]["elapsed_seconds"], 3)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.name):
        parser.error("name 必须为不超过 40 字符的安全实验名")
    if args.action == "prepare":
        if not args.seed or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.seed):
            parser.error("prepare 需要有效的 --seed")
        prepare(args.name, args.seed)
    else:
        collect(args.name)
