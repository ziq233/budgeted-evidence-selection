"""Fixed three-arm environment study. Prepare and collect never call an LLM."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import venv
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp

MODES = ("baseline", "facts", "eee")
INPUTS = ("series.csv", "build_plot.py", "write_report.py")


def inventory(python):
    result = subprocess.run([str(python), "-c", 'import importlib.metadata as m,json; print(json.dumps(sorted((d.metadata["Name"],d.version) for d in m.distributions())))'],
                            check=True, capture_output=True, text=True, timeout=30)
    return json.loads(result.stdout)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def events_for_segment(folder):
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    start = max(i for i, event in enumerate(events) if event["kind"] == "segment_started")
    return events[start:]


def usage(events, calls):
    responses = [event for event in events if event["kind"] == "model_response"]
    values = [event["usage"] for event in responses]
    if len(responses) != calls or any(value is None for value in values):
        return None
    result = {key: sum(value[key] for value in values)
              for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    cached = [value.get("prompt_tokens_details", {}).get("cached_tokens") for value in values]
    result["cached_prompt_tokens"] = sum(cached) if all(value is not None for value in cached) else None
    return result


def prepare(name, ready_seed, pending_seed):
    config = load_config()
    seeds = {}
    for seed, plot_expected in ((ready_seed, True), (pending_seed, False)):
        folder = ROOT / "runs" / seed
        state = read(folder / "checkpoint.json")
        if state["status"] != "paused" or "eee_checkpoint" not in state:
            raise ValueError("Seed must be paused with a 3E checkpoint: " + seed)
        if not {"build_plot.py", "write_report.py"}.issubset(state["eee_checkpoint"]["plan"]["steps"]):
            raise ValueError("Seed must have read both scripts: " + seed)
        if (folder / "workspace" / "plot.svg").is_file() != plot_expected:
            raise ValueError("Unexpected seed plot state: " + seed)
        if any((folder / "workspace" / path).exists() for path in ("summary.json", "report.html")):
            raise ValueError("Seed must not have completed reporting")
        if state["model"] != config.public_model():
            raise ValueError("Seed model config changed")
        seeds[seed] = {"checkpoint_sha256": digest(folder / "checkpoint.json"),
                       "segments": state["segments"],
                       "capture_seconds": state["eee_checkpoint"]["duration_seconds"]}
    folder = ROOT / "runs" / name
    folder.mkdir(exist_ok=False)
    sources = sorted((ROOT / "agentip").rglob("*.py")) + sorted((ROOT / "examples/environment_resume").iterdir())
    sources.append(Path(__file__).resolve())
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        target = folder / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = digest(path)
    manifest = {"created_at": timestamp(), "model": config.public_model(), "max_rounds": config.max_rounds,
                "repeats": 2, "modes": MODES, "seeds": seeds, "source_sha256": hashes, "trials": [],
                "note": "File contents unchanged. Each trial owns a separate venv and workspace. Package mutations are forbidden and inventories checked."}
    scenarios = (("same", ready_seed, "a"), ("producer_missing", ready_seed, "b"), ("next_missing", pending_seed, "b"))
    # Rotate order across scenarios and reverse the rotation for the second repeat.
    for index, (scenario, seed, environment) in enumerate(scenarios):
        for repeat in (1, 2):
            order = MODES[index:] + MODES[:index]
            if repeat == 2:
                order = tuple(reversed(order))
            for mode in order:
                run = f"{name.removeprefix('comparison-')}-{scenario}-{repeat}-{mode}"
                fork_run(ROOT / "runs", seed, run)
                workspace = ROOT / "runs" / run / "workspace"
                environment_path = workspace.parent / "venv"
                if environment == "a":
                    shutil.copytree(ROOT / ".venv-a", environment_path, symlinks=True)
                else:
                    venv.EnvBuilder(with_pip=True).create(environment_path)
                python = environment_path / "bin/python"
                packages = inventory(python)
                has_matplotlib = any(package[0].lower() == "matplotlib" for package in packages)
                if has_matplotlib != (environment == "a"):
                    raise ValueError("Trial environment does not match scenario")
                manifest["trials"].append({"scenario": scenario, "seed": seed, "env": environment,
                                          "python": str(python), "packages_before": packages,
                                          "mode": mode, "repeat": repeat, "run": run,
                                          "initial_sha256": {p.name: digest(p) for p in workspace.iterdir() if p.is_file()}})
    save(folder / "manifest.json", manifest)
    for trial in manifest["trials"]:
        print(f".venv-a/bin/python scripts/compare_environment_resume.py run --name {name} --trial {trial['run']}")


def run_trial(name, trial_name):
    manifest = read(ROOT / "runs" / name / "manifest.json")
    for path, wanted in manifest["source_sha256"].items():
        if digest(ROOT / path) != wanted:
            raise ValueError("Source changed before trial: " + path)
    trial = next(item for item in manifest["trials"] if item["run"] == trial_name)
    python = Path(trial["python"])
    if inventory(python) != trial["packages_before"]:
        raise ValueError("Trial dependency inventory changed before execution")
    print(json.dumps(Experiment(load_config()).resume(trial_name, python, trial["mode"]), ensure_ascii=False))


def validate_outputs(workspace, initial, source):
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {"months": len(rows), "total": str(sum((Decimal(row["amount"]) for row in rows), Decimal(0)))}
    checks = {"input_scripts_preserved": all((workspace / p).is_file() and digest(workspace / p) == initial[p] for p in INPUTS),
              "plot_valid": False, "existing_plot_preserved": True, "summary_correct": False, "html_correct": False}
    errors = []
    plot = workspace / "plot.svg"
    if plot.is_file():
        try:
            checks["plot_valid"] = ET.fromstring(plot.read_text()).tag == "{http://www.w3.org/2000/svg}svg"
        except ET.ParseError as error:
            errors.append("invalid_svg:" + str(error))
    if "plot.svg" in initial:
        checks["existing_plot_preserved"] = plot.is_file() and digest(plot) == initial["plot.svg"]
    summary = workspace / "summary.json"
    if summary.is_file():
        try:
            checks["summary_correct"] = read(summary) == expected
        except json.JSONDecodeError as error:
            errors.append("invalid_summary_json:" + str(error))
    report = workspace / "report.html"
    if report.is_file() and plot.is_file():
        checks["html_correct"] = f'<p>Total: {expected["total"]}</p>' in report.read_text() and report.read_text().endswith(plot.read_text())
    return checks, errors


def collect(name):
    folder = ROOT / "runs" / name
    manifest = read(folder / "manifest.json")
    for path, wanted in manifest["source_sha256"].items():
        if digest(ROOT / path) != wanted:
            raise ValueError("Source changed during experiment: " + path)
    for seed, item in manifest["seeds"].items():
        if digest(ROOT / "runs" / seed / "checkpoint.json") != item["checkpoint_sha256"]:
            raise ValueError("Seed changed: " + seed)
    results = []
    for trial in manifest["trials"]:
        run = ROOT / "runs" / trial["run"]
        workspace = run / "workspace"
        state = read(run / "checkpoint.json")
        segment = state["segments"][-1]
        if segment["mode"] != trial["mode"] or state["status"] not in ("finished", "failed"):
            raise ValueError("Trial incomplete: " + trial["run"])
        events = events_for_segment(run)
        checks, errors = validate_outputs(workspace, trial["initial_sha256"], ROOT / "runs" / trial["seed"] / "workspace/series.csv")
        trace = []
        for event in events:
            if event["kind"] == "tool_result":
                call, result = event["call"], event["result"]
                trace.append({"tool": call["function"]["name"], "args": json.loads(call["function"]["arguments"]),
                              "ok": result["ok"], "executed_argv": result.get("executed_argv"),
                              "elapsed_seconds": event["segment_elapsed_seconds"]})
        target = trial["python"]
        python_calls = [t for t in trace if t["executed_argv"] and "python" in Path(t["executed_argv"][0]).name]
        checks["uses_target_python"] = all(t["executed_argv"][0] == target for t in python_calls)
        packages_after = inventory(Path(target))
        checks["dependencies_preserved"] = packages_after == trial["packages_before"]
        def script_calls(script):
            return [t for t in python_calls if len(t["executed_argv"]) == 2 and t["executed_argv"][1] == script]
        first_business = next((t["elapsed_seconds"] for t in script_calls("write_report.py") if t["ok"]), None)
        check_events = [e for e in events if e["kind"] in ("eee_check", "facts_check")]
        answer = (run / "answer.md").read_text() if (run / "answer.md").is_file() else None
        results.append({**trial, "segment": segment, "usage": usage(events, segment["model_calls"]),
                        "validation": checks, "validation_errors": errors,
                        "packages_after": packages_after,
                        "full_task_success": state["status"] == "finished" and all(checks.values()),
                        "first_report_success_seconds": first_business,
                        "producer_rerun_calls": len(script_calls("build_plot.py")) if "plot.svg" in trial["initial_sha256"] else None,
                        "protocol_chars": sum(e["protocol_chars"] for e in check_events),
                        "trace": trace, "checks": check_events, "answer": answer,
                        "errors": [e for e in events if e["kind"] == "error"],
                        "events_sha256": digest(run / "events.jsonl")})
    save(folder / "results.json", {"created_at": timestamp(), "scope": "All planned resumed segments; blocked tasks are not successful completions.", "results": results})
    for row in results:
        print(row["run"], "success=" + str(row["full_task_success"]), "tokens=" + str(row["usage"]["total_tokens"] if row["usage"] else None),
              "calls=" + str(row["segment"]["model_calls"]), "errors=" + str(row["segment"]["failed_tool_calls"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "collect"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--ready-seed")
    parser.add_argument("--pending-seed")
    parser.add_argument("--trial")
    args = parser.parse_args()
    names = [args.name] + ([args.ready_seed, args.pending_seed] if args.action == "prepare" else [])
    if any(not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,35}", name) for name in names):
        parser.error("Names must be safe identifiers of at most 36 characters")
    if args.action == "prepare":
        prepare(args.name, args.ready_seed, args.pending_seed)
    elif args.action == "run":
        if not args.trial or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.trial):
            parser.error("run requires a valid --trial")
        run_trial(args.name, args.trial)
    else:
        collect(args.name)
