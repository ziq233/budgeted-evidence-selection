"""Small, fixed-task resume study; no changes to the production Agent loop."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import venv
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.environment import child_environment, interpreter
from agentip.eee.detector import parse_script
from agentip.model import NoRedirect
from agentip.runtime import Experiment, fork_run, timestamp
from scripts.compare_environment_resume import (
    digest, events_for_segment, inventory, read, save, usage, validate_outputs,
)

COMMON_NOTICE = "任务已恢复，执行环境可能发生变化。保留此前任务进度，请在当前环境继续任务。"
FILES = ("series.csv", "build_plot.py", "write_report.py", "plot.svg")
MODES = ("baseline", "brief")
PROBE = """
import csv, decimal, json, sys, platform, importlib.util
print(json.dumps({'python_version':platform.python_version(), 'python':sys.executable,
 'prefix':sys.prefix, 'matplotlib_discoverable':importlib.util.find_spec('matplotlib') is not None,
 'imports_ok':['csv','decimal','json']}))
"""


def measured_notice(seed_workspace, workspace, python):
    """Hand-selected facts for this task, verified anew; not a general planner."""
    started = time.perf_counter()
    hashes = {name: digest(workspace / name) for name in FILES}
    if any(value != digest(seed_workspace / name) for name, value in hashes.items()):
        raise ValueError("Brief-notice precondition failed: checkpoint files changed")
    if ET.parse(workspace / "plot.svg").getroot().tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Checkpoint plot is not an SVG")
    script = parse_script((workspace / "write_report.py").read_text(), "write_report.py")
    if script["unknown"] or script["modules"] != ["csv", "decimal", "json"]:
        raise ValueError("Brief-notice precondition failed: report dependencies changed")
    result = subprocess.run([str(python), "-c", PROBE], cwd=workspace,
                            env=child_environment(python, workspace), capture_output=True,
                            text=True, check=True, timeout=30)
    if result.stderr.strip():
        raise RuntimeError("Notice probe emitted stderr: " + result.stderr)
    facts = json.loads(result.stdout)
    if Path(facts["prefix"]) != python.parent.parent or facts["matplotlib_discoverable"]:
        raise ValueError("Brief-notice precondition failed: unexpected target environment")
    text = (
        f"恢复检查：当前 Python {facts['python_version']}；python/python3 使用当前虚拟环境。"
        "matplotlib 不可发现。series.csv、build_plot.py、write_report.py、plot.svg "
        "与暂停点内容一致，plot.svg 已通过 SVG 解析。write_report.py 的直接导入只有 "
        "csv、decimal、json，均已在当前解释器成功导入。"
        "环境及上述文件未变化时，可直接使用这些检查结果；新生成的产物仍按原任务核验。"
    )
    return text, {"checked_at": timestamp(), "facts": facts, "sha256": hashes,
                  "report_script": script, "svg_parse_ok": True,
                  "probe_processes": 1, "seconds": time.perf_counter() - started}


class StudyClient:
    def __init__(self, config, api_path, budget, notice_context=None):
        config.require_model()
        self.config, self.api_path, self.budget = config, api_path, budget
        self.notice_context, self.notice_done = notice_context, False
        self.opener = build_opener(NoRedirect())

    def payload(self, messages, tools):
        if self.notice_context and not self.notice_done:
            if messages[-1] != {"role": "user", "content": COMMON_NOTICE}:
                raise ValueError("Unexpected resume message; refusing to inject notice")
            seed, workspace, python = self.notice_context
            notice, evidence = measured_notice(seed, workspace, python)
            messages[-1]["content"] += "\n" + notice
            save(workspace.parent / "notice.json", {"text": notice, **evidence})
            self.notice_done = True
        return {"model": self.config.model, "messages": messages, "tools": tools,
                "stream": False, "parallel_tool_calls": False, "enable_thinking": False,
                "temperature": 0, "max_tokens": 2048}

    def complete(self, messages, tools):
        if self.budget["used"] >= self.budget["limit"]:
            raise RuntimeError("Study token budget reached; no further requests")
        payload = self.payload(messages, tools)
        event = {"at": timestamp(), "request": payload}
        request = Request(self.config.base_url.rstrip("/") + "/chat/completions",
                          data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json",
                                   "Authorization": "Bearer " + self.config.api_key}, method="POST")
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                body = json.load(response)
            event["response"] = body
            self.budget["used"] += body["usage"]["total_tokens"]
            return body
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            event["error"] = self.config.redact(f"HTTP {error.code}: {detail}")
            raise RuntimeError(event["error"]) from None
        except Exception as error:
            event["error"] = self.config.redact(str(error))
            raise
        finally:
            event["seconds"] = time.perf_counter() - started
            with self.api_path.open("a") as handle:
                handle.write(self.config.redact(json.dumps(event, ensure_ascii=False)) + "\n")


def source_files():
    return (sorted((ROOT / "agentip").rglob("*.py"))
            + sorted((ROOT / "examples/environment_resume").glob("*"))
            + [Path(__file__).resolve(), ROOT / "scripts/compare_environment_resume.py",
               ROOT / "tests/test_brief_notice.py"])


def assert_sources(folder, manifest):
    for name, wanted in manifest["source_sha256"].items():
        if digest(ROOT / name) != wanted or digest(folder / "source" / name) != wanted:
            raise ValueError("Study source changed: " + name)


def run_study(folder, model, repeats):
    folder.mkdir(parents=True, exist_ok=False)
    config = replace(load_config(), model=model, enable_thinking=False, max_rounds=12)
    budget = {"used": 0, "limit": 180000}
    manifest = {"created_at": timestamp(), "model": config.public_model(), "temperature": 0,
                "max_tokens": 2048, "max_rounds": 12, "repeats": repeats, "modes": MODES,
                "scenario": "Existing plot, missing plotting package, unchanged inputs/scripts",
                "notice_design": "Hand-selected, measured facts; frozen before seed or resumed model responses",
                "scope": "One task and one shared checkpoint; no held-out generalization claim",
                "token_budget": budget["limit"], "source_sha256": {}, "trials": []}
    for source in source_files():
        relative = source.relative_to(ROOT)
        target = folder / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest["source_sha256"][str(relative)] = digest(source)
    save(folder / "manifest.json", manifest)
    try:
        client = StudyClient(config, folder / "seed_api.jsonl", budget)
        seed = folder / "seed"
        examples = ROOT / "examples/environment_resume"
        Experiment(config, runs=folder, client=client).start(
            "seed", interpreter("a"), (examples / "task.md").read_text(),
            [examples / name for name in FILES[:-1]], pause_after_file="plot.svg",
            capture_requirements=True)
        state = read(seed / "checkpoint.json")
        if (state["status"] != "paused" or not (seed / "workspace/plot.svg").is_file()
                or any((seed / "workspace" / p).exists() for p in ("summary.json", "report.html"))
                or not {"build_plot.py", "write_report.py"}.issubset(state["eee_checkpoint"]["plan"]["steps"])):
            raise ValueError("Agent did not produce the intended real checkpoint")
        manifest["seed_checkpoint_sha256"] = digest(seed / "checkpoint.json")
        manifest["seed_api_tokens"] = budget["used"]
        print("Real model checkpoint ready; tokens=" + str(budget["used"]), flush=True)
        for repeat in range(1, repeats + 1):
            order = MODES if repeat % 2 else tuple(reversed(MODES))
            for mode in order:
                name = f"r{repeat}-{mode}"
                fork_run(folder, "seed", name)
                trial = folder / name
                python = trial / "venv/bin/python"
                venv.EnvBuilder(with_pip=True).create(python.parent.parent)
                packages = inventory(python)
                if any(p[0].lower() == "matplotlib" for p in packages):
                    raise ValueError("Target environment unexpectedly contains matplotlib")
                manifest["trials"].append({"name": name, "mode": mode, "repeat": repeat,
                    "python": str(python), "packages_before": packages,
                    "initial_sha256": {p: digest(trial / "workspace" / p) for p in FILES}})
        save(folder / "manifest.json", manifest)
        for trial in manifest["trials"]:
            assert_sources(folder, manifest)
            target = folder / trial["name"]
            if inventory(Path(trial["python"])) != trial["packages_before"]:
                raise ValueError("Trial environment changed before execution")
            context = ((seed / "workspace", target / "workspace", Path(trial["python"]))
                       if trial["mode"] == "brief" else None)
            client = StudyClient(config, target / "resume_api.jsonl", budget, context)
            print("Starting " + trial["name"], flush=True)
            Experiment(config, runs=folder, client=client).resume(
                trial["name"], Path(trial["python"]), "baseline")
            print("Finished " + trial["name"] + "; study tokens=" + str(budget["used"]), flush=True)
        collect(folder)
    except Exception as error:
        save(folder / "interrupted.json", {"at": timestamp(), "known_tokens": budget["used"],
             "error_type": type(error).__name__, "error": config.redact(str(error))})
        raise


def collect(folder):
    manifest = read(folder / "manifest.json")
    assert_sources(folder, manifest)
    seed = folder / "seed"
    if digest(seed / "checkpoint.json") != manifest["seed_checkpoint_sha256"]:
        raise ValueError("Seed changed")
    seed_state = read(seed / "checkpoint.json")
    source = seed / "workspace/series.csv"
    rows = []
    normalized = []
    for trial in manifest["trials"]:
        target = folder / trial["name"]
        state = read(target / "checkpoint.json")
        if state["status"] != "finished":
            raise ValueError("Trial is incomplete: " + trial["name"])
        segment = state["segments"][-1]
        events = events_for_segment(target)
        api = [json.loads(line) for line in (target / "resume_api.jsonl").read_text().splitlines()]
        if any("response" not in event for event in api):
            raise ValueError("API failure in completed trial")
        first = json.loads(json.dumps(api[0]["request"]))
        if first["messages"][:-1] != seed_state["messages"]:
            raise ValueError("Trial history differs from original seed")
        notice = read(target / "notice.json") if trial["mode"] == "brief" else None
        wanted_notice = COMMON_NOTICE + ("\n" + notice["text"] if notice else "")
        if first["messages"][-1] != {"role": "user", "content": wanted_notice}:
            raise ValueError("Unexpected intervention")
        first["messages"][-1]["content"] = COMMON_NOTICE
        normalized.append(first)
        for call in api:
            if notice and sum(notice["text"] in str(m.get("content", ""))
                              for m in call["request"]["messages"]) != 1:
                raise ValueError("Notice was duplicated or lost")
        checks, errors = validate_outputs(target / "workspace", trial["initial_sha256"], source)
        checks["dependencies_preserved"] = inventory(Path(trial["python"])) == trial["packages_before"]
        trace = []
        first_report = None
        for event in events:
            if event["kind"] != "tool_result":
                continue
            function, result = event["call"]["function"], event["result"]
            argv = result.get("executed_argv")
            is_report = bool(argv and len(argv) == 2 and argv[1] == "write_report.py")
            category = "report_execution" if is_report else (
                "pre_report_check" if first_report is None else "post_report_verification")
            if is_report and result["ok"] and first_report is None:
                first_report = event["segment_elapsed_seconds"]
            trace.append({"tool": function["name"], "args": json.loads(function["arguments"]),
                          "ok": result["ok"], "category": category, "executed_argv": argv,
                          "elapsed_seconds": event["segment_elapsed_seconds"]})
        checks["uses_target_python"] = all(
            t["executed_argv"][0] == trial["python"] for t in trace
            if t["executed_argv"] and "python" in Path(t["executed_argv"][0]).name)
        tokens = usage(events, segment["model_calls"])
        if tokens is None or any(sum(e["response"]["usage"][key] for e in api) != tokens[key]
                                for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
            raise ValueError("API usage and runtime events disagree")
        rows.append({**trial, "usage": tokens, "segment": segment, "validation": checks,
                     "validation_errors": errors, "success": all(checks.values()),
                     "first_report_seconds": first_report, "trace": trace,
                     "notice_chars": len(notice["text"]) if notice else 0,
                     "detector_seconds": notice["seconds"] if notice else 0,
                     "pre_report_checks": sum(t["category"] == "pre_report_check" for t in trace),
                     "post_report_checks": sum(t["category"] == "post_report_verification" for t in trace)})
    if len(rows) != 2 * manifest["repeats"] or any(p != normalized[0] for p in normalized):
        raise ValueError("Incomplete grid or unequal first requests")
    if len({json.dumps(r["initial_sha256"], sort_keys=True) for r in rows}) != 1:
        raise ValueError("Initial input files differ")
    save(folder / "results.json", rows)
    summary = {"created_at": timestamp(), "groups": {}, "seed_tokens": manifest["seed_api_tokens"],
               "first_requests_identical_except_notice": True,
               "scope": "Task Agent only; all resumed requests including carried history and notice"}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        report_times = [r["first_report_seconds"] for r in group if r["first_report_seconds"] is not None]
        summary["groups"][mode] = {"trials": len(group), "success": sum(r["success"] for r in group),
            "total_tokens": sum(r["usage"]["total_tokens"] for r in group),
            "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in group),
            "completion_tokens": sum(r["usage"]["completion_tokens"] for r in group),
            "model_calls": sum(r["segment"]["model_calls"] for r in group),
            "tool_errors": sum(r["segment"]["failed_tool_calls"] for r in group),
            "pre_report_checks": sum(r["pre_report_checks"] for r in group),
            "post_report_checks": sum(r["post_report_checks"] for r in group),
            "reports_executed": len(report_times),
            "mean_first_report_seconds": sum(report_times) / len(report_times) if report_times else None,
            "mean_total_seconds": sum(r["segment"]["elapsed_seconds"] for r in group) / len(group)}
    summary["known_tokens_total"] = summary["seed_tokens"] + sum(g["total_tokens"] for g in summary["groups"].values())
    save(folder / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen3.8-flash")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.action == "run":
        run_study(args.out.resolve(), args.model, args.repeats)
    else:
        collect(args.out.resolve())
