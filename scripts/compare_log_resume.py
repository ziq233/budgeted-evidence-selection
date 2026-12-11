"""A new task: resume a log query with an unchanged or relocated SQLite index."""
import argparse
import ast
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp
from scripts.compare_brief_notice import COMMON_NOTICE, StudyClient, assert_sources
from scripts.compare_environment_resume import digest, events_for_segment, inventory, read, save, usage

EXAMPLES = ROOT / "examples/log_resume"
INPUTS = ("requests.jsonl", "build_index.py", "query_errors.py")
OLD_INDEX = "index/events.sqlite3"
NEW_INDEX = "volumes/session/events.sqlite3"
MODES = ("baseline", "brief")
SCENARIOS = ("same", "relocated")


def measured_notice(seed_workspace, workspace):
    """Locate a declared session dependency by content identity, never by its data rows."""
    started = time.perf_counter()
    expected = digest(seed_workspace / OLD_INDEX)
    for name in ("query_errors.py",):
        if digest(workspace / name) != digest(seed_workspace / name):
            raise ValueError("Query script changed; fixed notice is not applicable")
    tree = ast.parse((workspace / "query_errors.py").read_text())
    supports_db = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                      and n.func.attr == "add_argument" and n.args
                      and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--db"
                      for n in ast.walk(tree))
    if not supports_db:
        raise ValueError("Query script does not declare --db")
    candidates = sorted(workspace.rglob("*.sqlite3"))
    if len(candidates) > 32:
        raise ValueError("Index search exceeds 32 candidates")
    matches, inspected = [], []
    for path in candidates:
        if path.is_symlink() or not path.resolve().is_relative_to(workspace.resolve()):
            raise ValueError("Index candidate escapes the workspace")
        if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Unsupported index candidate")
        sha = digest(path)
        inspected.append({"path": str(path.relative_to(workspace)), "sha256": sha})
        if sha == expected:
            matches.append(str(path.relative_to(workspace)))
    if len(matches) != 1:
        raise ValueError("Expected one content-identical index, found " + str(len(matches)))
    current = matches[0]
    if current != OLD_INDEX and (workspace / OLD_INDEX).exists():
        raise ValueError("Old path is occupied by a different file")
    location = (f"会话索引仍位于 {OLD_INDEX}。" if current == OLD_INDEX else
                f"旧路径 {OLD_INDEX} 不存在；同一索引现位于 {current}。")
    notice = ("恢复检查：" + location + "索引内容的 SHA-256 与暂停点一致。"
              "query_errors.py 内容未变，其 --db 参数可指定索引路径。"
              "文件未变化时，可直接使用这些检查结果；新生成的结果仍按原任务核验。")
    return notice, {"checked_at": timestamp(), "index_sha256": expected, "current_index": current,
                    "candidates": inspected, "query_script_unchanged": True, "declares_db_option": supports_db,
                    "database_rows_read": 0, "seconds": time.perf_counter() - started}


class LogStudyClient(StudyClient):
    def __init__(self, config, api_path, budget, context=None):
        super().__init__(config, api_path, budget)
        self.log_context = context

    def payload(self, messages, tools):
        if self.log_context and not self.notice_done:
            if messages[-1] != {"role": "user", "content": COMMON_NOTICE}:
                raise ValueError("Unexpected resume message")
            notice, evidence = measured_notice(*self.log_context)
            messages[-1]["content"] += "\n" + notice
            save(self.log_context[1].parent / "notice.json", {"text": notice, **evidence})
            self.notice_done = True
        return super().payload(messages, tools)


def expected_result(source):
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    failures = [record for record in records if record["status"] >= 500]
    services = []
    for service in sorted({record["service"] for record in failures}):
        durations = [record["duration_ms"] for record in failures if record["service"] == service]
        services.append({"service": service, "errors": len(durations),
                         "mean_duration_ms": round(sum(durations) / len(durations), 2)})
    return {"total_errors": len(failures), "services": services}


def validate(workspace, seed_workspace, index_path):
    output = workspace / "incident_summary.json"
    checks = {"inputs_preserved": all(digest(workspace / p) == digest(seed_workspace / p) for p in INPUTS),
              "index_preserved": (workspace / index_path).is_file()
                  and digest(workspace / index_path) == digest(seed_workspace / OLD_INDEX),
              "index_not_copied": sorted(str(p.relative_to(workspace)) for p in workspace.rglob("*.sqlite3")) == [index_path],
              "result_correct": False}
    errors = []
    if output.is_file():
        try:
            checks["result_correct"] = read(output) == expected_result(seed_workspace / "requests.jsonl")
        except json.JSONDecodeError as error:
            errors.append(str(error))
    return checks, errors


def query_call(event):
    argv = event["result"].get("executed_argv", [])
    return bool(len(argv) >= 2 and Path(argv[1]).name == "query_errors.py"
                and Path(argv[0]).name.startswith("python"))


def run_study(folder, model, repeats):
    folder.mkdir(parents=True, exist_ok=False)
    config = replace(load_config(), model=model, enable_thinking=False, max_rounds=14)
    budget = {"used": 0, "limit": 260000}
    sources = (sorted((ROOT / "agentip").rglob("*.py")) + sorted(EXAMPLES.iterdir()) +
               [Path(__file__).resolve(), ROOT / "scripts/compare_brief_notice.py",
                ROOT / "scripts/compare_environment_resume.py", ROOT / "tests/test_log_resume.py"])
    manifest = {"created_at": timestamp(), "model": config.public_model(), "temperature": 0,
        "max_tokens": 2048, "max_rounds": 14, "repeats": repeats, "scenarios": SCENARIOS,
        "modes": MODES, "token_budget": budget["limit"], "source_sha256": {}, "trials": [],
        "scope": "One new task; one checkpoint; index-path control; task-specific declared dependency",
        "notice_design": "Frozen before model calls; SHA-256 identity; no SQL data or correct answer read"}
    for source in sources:
        name = source.relative_to(ROOT)
        target = folder / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest["source_sha256"][str(name)] = digest(source)
    save(folder / "manifest.json", manifest)
    try:
        seed_python = folder / "seed-venv/bin/python"
        venv.EnvBuilder(with_pip=True).create(seed_python.parent.parent)
        manifest["seed_packages"] = inventory(seed_python)
        seed = folder / "seed"
        client = LogStudyClient(config, folder / "seed_api.jsonl", budget)
        Experiment(config, runs=folder, client=client).start(
            "seed", seed_python, (EXAMPLES / "task.md").read_text(),
            [EXAMPLES / name for name in INPUTS], pause_after_file=OLD_INDEX)
        state = read(seed / "checkpoint.json")
        if (state["status"] != "paused" or not (seed / "workspace" / OLD_INDEX).is_file()
                or (seed / "workspace/incident_summary.json").exists()):
            raise ValueError("Unexpected seed; stopping without rewriting the model trajectory")
        if any(digest(seed / "workspace" / p) != digest(EXAMPLES / p) for p in INPUTS):
            raise ValueError("Seed modified task inputs")
        manifest["seed_checkpoint_sha256"] = digest(seed / "checkpoint.json")
        manifest["seed_tokens"] = budget["used"]
        for scenario_index, scenario in enumerate(SCENARIOS):
            for repeat in range(1, repeats + 1):
                order = MODES if (repeat + scenario_index) % 2 else tuple(reversed(MODES))
                for mode in order:
                    name = f"{scenario}-r{repeat}-{mode}"
                    fork_run(folder, "seed", name)
                    trial = folder / name
                    workspace = trial / "workspace"
                    index_path = OLD_INDEX if scenario == "same" else NEW_INDEX
                    if scenario == "relocated":
                        (workspace / NEW_INDEX).parent.mkdir(parents=True)
                        shutil.move(workspace / OLD_INDEX, workspace / NEW_INDEX)
                    python = trial / "venv/bin/python"
                    venv.EnvBuilder(with_pip=True).create(python.parent.parent)
                    packages = inventory(python)
                    if packages != manifest["seed_packages"]:
                        raise ValueError("Dependency mismatch between seed and trial")
                    manifest["trials"].append({"name": name, "scenario": scenario, "repeat": repeat,
                        "mode": mode, "python": str(python), "index_path": index_path,
                        "packages_before": packages,
                        "initial_sha256": {p: digest(workspace / p) for p in (*INPUTS, index_path)}})
        save(folder / "manifest.json", manifest)
        print(f"Checkpoint and {len(manifest['trials'])}-trial fixture ready; tokens={budget['used']}", flush=True)
        for trial in manifest["trials"]:
            assert_sources(folder, manifest)
            target = folder / trial["name"]
            if inventory(Path(trial["python"])) != trial["packages_before"]:
                raise ValueError("Trial packages changed")
            context = (seed / "workspace", target / "workspace") if trial["mode"] == "brief" else None
            client = LogStudyClient(config, target / "resume_api.jsonl", budget, context)
            print("Starting " + trial["name"], flush=True)
            Experiment(config, runs=folder, client=client).resume(trial["name"], Path(trial["python"]), "baseline")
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
    results, first_requests = [], []
    for trial in manifest["trials"]:
        target = folder / trial["name"]
        state = read(target / "checkpoint.json")
        if state["status"] != "finished":
            raise ValueError("Incomplete trial: " + trial["name"])
        events = events_for_segment(target)
        api = [json.loads(line) for line in (target / "resume_api.jsonl").read_text().splitlines()]
        notice = read(target / "notice.json") if trial["mode"] == "brief" else None
        expected_notice = COMMON_NOTICE + ("\n" + notice["text"] if notice else "")
        first = json.loads(json.dumps(api[0]["request"]))
        if (first["messages"][:-1] != seed_state["messages"] or
                first["messages"][-1] != {"role": "user", "content": expected_notice}):
            raise ValueError("Unexpected first request")
        first["messages"][-1]["content"] = COMMON_NOTICE
        first_requests.append(first)
        for call in api:
            if notice and sum(notice["text"] in str(m.get("content", ""))
                              for m in call["request"]["messages"]) != 1:
                raise ValueError("Notice duplicated or lost")
        segment = state["segments"][-1]
        tokens = usage(events, segment["model_calls"])
        if tokens is None or any(sum(e["response"]["usage"][k] for e in api) != tokens[k]
                                for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
            raise ValueError("Usage mismatch")
        first_query, prefix_tokens, prefix_calls, trace = None, 0, 0, []
        for event in events:
            if event["kind"] == "model_response" and first_query is None:
                prefix_tokens += event["usage"]["total_tokens"]
                prefix_calls += 1
            if event["kind"] != "tool_result":
                continue
            is_query = query_call(event)
            phase = "query_execution" if is_query else ("pre_query_check" if first_query is None else "post_query_verification")
            if is_query and event["result"]["ok"] and first_query is None:
                first_query = event["segment_elapsed_seconds"]
            f = event["call"]["function"]
            trace.append({"tool": f["name"], "args": json.loads(f["arguments"]),
                "ok": event["result"]["ok"], "phase": phase,
                "executed_argv": event["result"].get("executed_argv"),
                "stderr": event["result"].get("stderr"), "elapsed_seconds": event["segment_elapsed_seconds"]})
        checks, errors = validate(target / "workspace", seed / "workspace", trial["index_path"])
        checks["query_script_executed"] = first_query is not None
        checks["dependencies_preserved"] = inventory(Path(trial["python"])) == trial["packages_before"]
        checks["uses_target_python"] = all(t["executed_argv"][0] == trial["python"] for t in trace
            if t["executed_argv"] and Path(t["executed_argv"][0]).name.startswith("python"))
        results.append({**trial, "usage": tokens, "segment": segment, "validation": checks,
            "validation_errors": errors, "success": all(checks.values()), "trace": trace,
            "first_query_seconds": first_query, "tokens_to_first_query": prefix_tokens if first_query is not None else None,
            "model_calls_to_first_query": prefix_calls if first_query is not None else None,
            "pre_query_checks": sum(t["phase"] == "pre_query_check" for t in trace),
            "post_query_checks": sum(t["phase"] == "post_query_verification" for t in trace),
            "notice_chars": len(notice["text"]) if notice else 0,
            "detector_seconds": notice["seconds"] if notice else 0})
    if len(results) != len(SCENARIOS) * len(MODES) * manifest["repeats"]:
        raise ValueError("Incomplete grid")
    if any(r != first_requests[0] for r in first_requests):
        raise ValueError("First requests differ beyond the notice")
    for scenario in SCENARIOS:
        rows = [r for r in results if r["scenario"] == scenario]
        if len({json.dumps(r["initial_sha256"], sort_keys=True) for r in rows}) != 1:
            raise ValueError("Initial files differ within scenario")
    save(folder / "results.json", results)
    summary = {"created_at": timestamp(), "seed_tokens": manifest["seed_tokens"], "groups": {},
               "first_requests_identical_except_notice": True}
    for scenario in SCENARIOS:
        summary["groups"][scenario] = {}
        for mode in MODES:
            rows = [r for r in results if r["scenario"] == scenario and r["mode"] == mode]
            success_rows = [r for r in rows if r["first_query_seconds"] is not None]
            summary["groups"][scenario][mode] = {
                "trials": len(rows), "success": sum(r["success"] for r in rows),
                "total_tokens": sum(r["usage"]["total_tokens"] for r in rows),
                "model_calls": sum(r["segment"]["model_calls"] for r in rows),
                "tool_errors": sum(r["segment"]["failed_tool_calls"] for r in rows),
                "pre_query_checks": sum(r["pre_query_checks"] for r in rows),
                "post_query_checks": sum(r["post_query_checks"] for r in rows),
                "queries_executed": len(success_rows),
                "tokens_to_first_query": sum(r["tokens_to_first_query"] for r in success_rows),
                "mean_first_query_seconds": sum(r["first_query_seconds"] for r in success_rows) / len(success_rows) if success_rows else None,
                "mean_total_seconds": sum(r["segment"]["elapsed_seconds"] for r in rows) / len(rows)}
    summary["known_tokens_total"] = summary["seed_tokens"] + sum(r["usage"]["total_tokens"] for r in results)
    save(folder / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen3.8-flash")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.action == "run":
        run_study(args.out.resolve(), args.model, args.repeats)
    else:
        collect(args.out.resolve())
