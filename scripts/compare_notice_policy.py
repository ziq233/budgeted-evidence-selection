"""Fixed resume-notice timing study; collect and tests never call a model.

Pilot: one real checkpoint and two baseline resumes. Formal: two independently
generated checkpoints, two scenarios, three policies, and two repeats (24 resumes).
The old notice text and old experiment sources are deliberately left unchanged.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp
from scripts.compare_brief_notice import COMMON_NOTICE, StudyClient, assert_sources
from scripts.compare_environment_resume import digest, events_for_segment, inventory, read, save
from scripts.compare_log_resume import EXAMPLES, INPUTS, NEW_INDEX, OLD_INDEX, SCENARIOS, measured_notice, validate

POLICIES = ("baseline", "always", "on_change")
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def trial_plan(stage):
    if stage not in ("pilot", "formal"):
        raise ValueError("stage must be pilot or formal")
    trials = []
    for seed_index in range(1 if stage == "pilot" else 2):
        seed = f"seed-{seed_index + 1}"
        for scenario_index, scenario in enumerate(SCENARIOS):
            for repeat in range(1, 2 if stage == "pilot" else 3):
                shift = (seed_index + scenario_index + repeat - 1) % len(POLICIES)
                order = POLICIES[shift:] + POLICIES[:shift]
                if stage == "pilot":
                    order = ("baseline",)
                for mode in order:
                    trials.append({"name": f"{seed}-{scenario}-r{repeat}-{mode}", "seed": seed,
                                   "scenario": scenario, "repeat": repeat, "mode": mode,
                                   "index_path": OLD_INDEX if scenario == "same" else NEW_INDEX,
                                   "execution_status": "unstarted"})
    return trials


class PolicyClient(StudyClient):
    """Reuse the recorded, no-retry transport; change only request settings/injection."""
    def __init__(self, config, api_path, budget, policy="baseline", context=None, max_tokens=8192):
        super().__init__(config, api_path, budget)
        if policy not in POLICIES or (policy != "baseline" and context is None):
            raise ValueError("Invalid policy or missing detector context")
        self.policy, self.context, self.max_tokens = policy, context, max_tokens

    def complete(self, messages, tools):
        before = self.budget["used"]
        body = super().complete(messages, tools)
        try:
            if checked_usage(body.get("usage")) is None:
                raise ValueError("API returned incomplete token usage")
        except ValueError:
            self.budget["used"] = before
            raise
        return body

    def payload(self, messages, tools):
        if self.context is not None and not self.notice_done:
            if messages[-1] != {"role": "user", "content": COMMON_NOTICE}:
                raise ValueError("Unexpected resume message; refusing notice injection")
            if self.policy != "baseline":
                text, evidence = measured_notice(*self.context)
                injected = self.policy == "always" or evidence["current_index"] != OLD_INDEX
                if injected:
                    messages[-1]["content"] += "\n" + text
                save(self.context[1].parent / "notice.json", {
                    "policy": self.policy, "text": text, "injected": injected, **evidence})
            self.notice_done = True
        return {"model": self.config.model, "messages": messages, "tools": tools,
                "stream": False, "parallel_tool_calls": False,
                "enable_thinking": self.config.enable_thinking,
                "temperature": 0, "max_tokens": self.max_tokens}


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def checked_usage(value):
    if not isinstance(value, dict) or any(value.get(key) is None for key in TOKEN_KEYS):
        return None
    if any(type(value[key]) is not int or value[key] < 0 for key in TOKEN_KEYS):
        raise ValueError("Token usage must contain nonnegative integers, excluding booleans")
    if value["prompt_tokens"] + value["completion_tokens"] != value["total_tokens"]:
        raise ValueError("API token usage does not add up")
    return value


def usage_summary(api, started):
    """Unknown usage stays unknown, with a separately named known returned total."""
    values = [event.get("response", {}).get("usage") for event in api]
    known = [value for value in values if checked_usage(value) is not None]
    complete = started and bool(api) and len(known) == len(api)
    totals = {key: sum(value[key] for value in known) if complete else None for key in TOKEN_KEYS}
    for label, group, field in (("cached_prompt_tokens", "prompt_tokens_details", "cached_tokens"),
                                ("reasoning_tokens", "completion_tokens_details", "reasoning_tokens")):
        details = [(value.get(group) or {}).get(field) for value in known]
        if any(v is not None and (type(v) is not int or v < 0) for v in details):
            raise ValueError("Detailed token usage must contain nonnegative integers")
        totals[label] = (sum(details) if complete and all(type(v) is int for v in details) else None)
    return {**totals, "complete": complete, "known_returned_tokens": sum(v["total_tokens"] for v in known),
            "api_attempts": len(api), "unknown_usage_requests": len(api) - len(known),
            "reported_models": sorted({str(e["response"].get("model")) for e in api if "response" in e}),
            "per_request_usage": values}


def script_invocation(event, script):
    argv = event.get("result", {}).get("executed_argv", [])
    return bool(len(argv) >= 2 and Path(argv[0]).name.startswith("python")
                and Path(argv[1]).name == script)


def successful_query(event):
    result = event.get("result", {})
    argv = result.get("executed_argv", [])
    if (not script_invocation(event, "query_errors.py") or not result.get("ok")
            or "--help" in argv or "-h" in argv):
        return False
    try:
        stdout = json.loads(result.get("stdout", ""))
    except json.JSONDecodeError:
        return False
    return isinstance(stdout, dict) and stdout.get("output") == "incident_summary.json"


def phase_metrics(events):
    tokens, known_tokens, calls, complete = 0, 0, 0, True
    first_tokens = first_seconds = first_calls = None
    pre, post, trace, repeated_queries, errors, queries, rebuilds = [], [], [], 0, 0, 0, 0
    found = False
    for event in events:
        if event["kind"] == "model_response":
            calls += 1
            value = (event.get("usage") or {}).get("total_tokens")
            if isinstance(value, int):
                known_tokens += value
                tokens += value
            else:
                complete = False
        if event["kind"] != "tool_result":
            continue
        result, function = event["result"], event["call"]["function"]
        argv = result.get("executed_argv", [])
        is_query = script_invocation(event, "query_errors.py") and "--help" not in argv and "-h" not in argv
        success = successful_query(event)
        rebuilds += int(script_invocation(event, "build_index.py"))
        errors += int(not result["ok"])
        item = {"tool": function["name"], "args": json.loads(function["arguments"]),
                "ok": result["ok"], "executed_argv": argv,
                "stderr": result.get("stderr"), "elapsed_seconds": event["segment_elapsed_seconds"]}
        if is_query:
            item["phase"] = "query_execution"
            queries += 1
        else:
            item["phase"] = "post_query_verification" if found else "pre_query_check"
            (post if found else pre).append(item)
        if success:
            if not found:
                first_tokens, first_seconds, first_calls = (tokens if complete else None,
                    event["segment_elapsed_seconds"], calls)
                found = True
            else:
                repeated_queries += 1
        trace.append(item)
    return {"tokens_to_first_query": first_tokens, "first_query_seconds": first_seconds,
            "model_calls_to_first_query": first_calls,
            "later_tokens": tokens - first_tokens if complete and first_tokens is not None else None,
            "event_total_tokens": tokens if complete else None, "known_event_tokens": known_tokens,
            "pre_query_checks": pre, "post_query_checks": post, "repeat_queries": repeated_queries,
            "query_calls": queries, "rebuild_index_calls": rebuilds, "tool_errors": errors, "trace": trace}


def assert_seed(seed, config):
    state = read(seed / "checkpoint.json")
    workspace = seed / "workspace"
    if (state["status"] != "paused" or state["model"] != config.public_model()
            or not (workspace / OLD_INDEX).is_file() or (workspace / "incident_summary.json").exists()):
        raise ValueError("Seed must pause after indexing and before querying")
    events = events_for_segment(seed)
    if any(script_invocation(event, "query_errors.py") for event in events):
        raise ValueError("Seed already invoked the query script; checkpoint is not admissible")
    if any(digest(workspace / name) != digest(EXAMPLES / name) for name in INPUTS):
        raise ValueError("Seed modified task inputs")
    if not any(script_invocation(event, "build_index.py") and event["result"]["ok"] for event in events):
        raise ValueError("Seed did not execute the original index builder")
    return state


def source_files():
    return (sorted((ROOT / "agentip").rglob("*.py")) + sorted(p for p in EXAMPLES.glob("*") if p.is_file()) +
            [Path(__file__).resolve(), ROOT / "scripts/compare_brief_notice.py",
             ROOT / "scripts/compare_environment_resume.py", ROOT / "scripts/compare_log_resume.py",
             ROOT / "tests/test_notice_policy.py", ROOT / "docs/notice-policy-plan-20260926.md"])


def run_study(folder, stage="pilot", model="qwen3.8-max", config_path=ROOT / "config.local.toml",
              token_limit=800000, enable_thinking=True, max_tokens=8192):
    folder = folder.resolve()
    config = replace(load_config(config_path), model=model, enable_thinking=enable_thinking, max_rounds=14)
    config.require_model()
    if token_limit <= 0 or max_tokens <= 0:
        raise ValueError("Token limits must be positive")
    folder.mkdir(parents=True, exist_ok=False)
    budget = {"used": 0, "limit": token_limit}
    manifest = {"created_at": timestamp(), "stage": stage, "model": config.public_model(),
                "temperature": 0, "max_tokens": max_tokens, "max_rounds": 14,
                "token_budget": token_limit, "token_budget_type": "soft; checked before each request",
                "source_sha256": {}, "seeds": {}, "trials": trial_plan(stage),
                "notice_design": "Original measured_notice text, once; timing is the only intervention",
                "scope": "One log task; independent model-generated histories, not independent tasks",
                "no_retries_or_model_fallback": True}
    for name in dict.fromkeys(t["seed"] for t in manifest["trials"]):
        manifest["seeds"][name] = {"execution_status": "unstarted"}
    save(folder / "manifest.json", manifest)
    active = None
    try:
        for source in source_files():
            relative = source.relative_to(ROOT)
            destination = folder / "source" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            manifest["source_sha256"][str(relative)] = digest(source)
        save(folder / "manifest.json", manifest)
        for name, record in manifest["seeds"].items():
            active = ("seed", name)
            python = folder / (name + "-venv") / "bin/python"
            venv.EnvBuilder(with_pip=True).create(python.parent.parent)
            record.update(python=str(python), packages_before=inventory(python), execution_status="running")
            save(folder / "manifest.json", manifest)
            print("Starting " + name, flush=True)
            client = PolicyClient(config, folder / (name + "_api.jsonl"), budget, max_tokens=max_tokens)
            Experiment(config, runs=folder, client=client).start(
                name, python, (EXAMPLES / "task.md").read_text(),
                [EXAMPLES / item for item in INPUTS], pause_after_file=OLD_INDEX)
            assert_seed(folder / name, config)
            if inventory(python) != record["packages_before"]:
                raise ValueError("Seed changed its dependency inventory")
            record.update(execution_status="ready", checkpoint_sha256=digest(folder / name / "checkpoint.json"),
                          workspace_sha256={p: digest(folder / name / "workspace" / p) for p in (*INPUTS, OLD_INDEX)},
                          usage=usage_summary(jsonl(folder / (name + "_api.jsonl")), True))
            save(folder / "manifest.json", manifest)
        for trial in manifest["trials"]:
            active = ("fixture", trial["name"])
            fork_run(folder, trial["seed"], trial["name"])
            workspace = folder / trial["name"] / "workspace"
            if trial["scenario"] == "relocated":
                (workspace / NEW_INDEX).parent.mkdir(parents=True)
                shutil.move(workspace / OLD_INDEX, workspace / NEW_INDEX)
            python = workspace.parent / "venv/bin/python"
            venv.EnvBuilder(with_pip=True).create(python.parent.parent)
            packages = inventory(python)
            if packages != manifest["seeds"][trial["seed"]]["packages_before"]:
                raise ValueError("Seed and trial dependency inventories differ")
            trial.update(python=str(python), packages_before=packages, execution_status="prepared",
                         initial_sha256={p: digest(workspace / p) for p in (*INPUTS, trial["index_path"])})
            save(folder / "manifest.json", manifest)
        assert_fixture_parity(manifest)
        for trial in manifest["trials"]:
            active = ("trial", trial["name"])
            assert_sources(folder, manifest)
            python, target = Path(trial["python"]), folder / trial["name"]
            if inventory(python) != trial["packages_before"]:
                raise ValueError("Trial dependencies changed before execution")
            if any(digest(target / "workspace" / p) != value for p, value in trial["initial_sha256"].items()):
                raise ValueError("Trial files changed before execution")
            trial.update(execution_status="running", started_at=timestamp())
            save(folder / "manifest.json", manifest)
            context = (folder / trial["seed"] / "workspace", target / "workspace")
            client = PolicyClient(config, target / "resume_api.jsonl", budget,
                                  trial["mode"], context, max_tokens)
            print("Starting " + trial["name"], flush=True)
            Experiment(config, runs=folder, client=client).resume(trial["name"], python, "baseline")
            trial.update(execution_status="finished", ended_at=timestamp())
            save(folder / "manifest.json", manifest)
            print(f"Finished {trial['name']}; returned tokens={budget['used']}", flush=True)
        active = None
        manifest.update(execution_status="finished", known_returned_tokens=budget["used"],
                        soft_limit_exceeded=budget["used"] > token_limit)
        save(folder / "manifest.json", manifest)
        collect(folder)
    except Exception as error:
        interruption = {"at": timestamp(), "known_returned_tokens": budget["used"],
                        "soft_limit_exceeded": budget["used"] > token_limit, "active": active,
                        "error_type": type(error).__name__, "error": config.redact(str(error))}
        manifest.update(execution_status="interrupted", known_returned_tokens=budget["used"],
                        soft_limit_exceeded=budget["used"] > token_limit)
        if active and active[0] == "seed":
            manifest["seeds"][active[1]]["execution_status"] = "failed"
        elif active and active[0] == "trial":
            next(t for t in manifest["trials"] if t["name"] == active[1])["execution_status"] = "failed"
        save(folder / "manifest.json", manifest)
        save(folder / "interrupted.json", interruption)
        try:
            collect(folder)
        except Exception as audit_error:
            interruption["collection_error"] = config.redact(str(audit_error))
            save(folder / "interrupted.json", interruption)
        raise


def assert_fixture_parity(manifest):
    for seed in manifest["seeds"]:
        for scenario in SCENARIOS:
            rows = [r for r in manifest["trials"] if r["seed"] == seed and r["scenario"] == scenario
                    and "initial_sha256" in r]
            for field in ("initial_sha256", "packages_before"):
                if len({json.dumps(r[field], sort_keys=True) for r in rows}) > 1:
                    raise ValueError("Trial fixtures differ: " + seed + "/" + scenario + "/" + field)


def assert_request_parity(folder, manifest, trial, api, notice, first_requests):
    if not api:
        return
    seed_state = read(folder / trial["seed"] / "checkpoint.json")
    first = deepcopy(api[0]["request"])
    injected = bool(notice and notice["injected"])
    expected = COMMON_NOTICE + ("\n" + notice["text"] if injected else "")
    if (first["messages"][:-1] != seed_state["messages"]
            or first["messages"][-1] != {"role": "user", "content": expected}):
        raise ValueError("Unexpected initial model history: " + trial["name"])
    fixed = {"model": manifest["model"]["model"], "enable_thinking": manifest["model"]["enable_thinking"],
             "temperature": manifest["temperature"], "max_tokens": manifest["max_tokens"],
             "stream": False, "parallel_tool_calls": False}
    if any(any(call["request"].get(key) != value for key, value in fixed.items()) for call in api):
        raise ValueError("Model configuration changed within the batch")
    if trial["mode"] == "baseline" and notice is not None:
        raise ValueError("Baseline unexpectedly ran the detector")
    if trial["mode"] != "baseline":
        if notice is None or notice["injected"] != (trial["mode"] == "always" or trial["scenario"] == "relocated"):
            raise ValueError("Notice policy does not match the measured scenario")
        for call in api:
            count = sum(notice["text"] in str(m.get("content", "")) for m in call["request"]["messages"])
            if count != int(injected):
                raise ValueError("Notice duplicated, lost, or injected on an unchanged path")
    key = (trial["seed"], trial["scenario"])
    first_requests.setdefault(key, {}).setdefault(trial["mode"], []).append(first)
    normalized = deepcopy(first)
    normalized["messages"][-1]["content"] = COMMON_NOTICE
    first_requests.setdefault((trial["seed"], "normalized"), {}).setdefault("all", []).append(normalized)


def sum_if_known(rows, get):
    values = [get(row) for row in rows]
    return sum(values) if values and all(value is not None for value in values) else None


def summarize_rows(rows):
    started = [r for r in rows if r["status"] != "unstarted"]
    queried = [r for r in started if r["phase"]["first_query_seconds"] is not None]
    return {"planned": len(rows), "started": len(started),
            "successful": sum(r["status"] == "success" for r in rows),
            "failed": sum(r["status"] == "failed" for r in rows),
            "unstarted": sum(r["status"] == "unstarted" for r in rows),
            "total_tokens": sum_if_known(started, lambda r: r["usage"]["total_tokens"]),
            "known_returned_tokens": sum(r["usage"]["known_returned_tokens"] for r in started),
            "unknown_usage_requests": sum(r["usage"]["unknown_usage_requests"] for r in started),
            "model_calls": sum(r["segment"]["model_calls"] for r in started if r["segment"]),
            "tool_errors": sum(r["phase"]["tool_errors"] for r in started),
            "queries_completed": len(queried),
            "tokens_to_first_query": sum_if_known(queried, lambda r: r["phase"]["tokens_to_first_query"]),
            "later_tokens": sum_if_known(queried, lambda r: r["phase"]["later_tokens"]),
            "pre_query_checks": sum(len(r["phase"]["pre_query_checks"]) for r in started),
            "post_query_checks": sum(len(r["phase"]["post_query_checks"]) for r in started),
            "repeat_queries": sum(r["phase"]["repeat_queries"] for r in started),
            "detector_seconds": sum_if_known(started, lambda r: r["detector_seconds"]),
            "mean_first_query_seconds": (sum(r["phase"]["first_query_seconds"] for r in queried) / len(queried)
                                         if queried else None),
            "mean_total_seconds": (sum(r["segment"]["elapsed_seconds"] for r in started) / len(started)
                                   if started and all(r["segment"] for r in started) else None)}


def collect(folder):
    manifest = read(folder / "manifest.json")
    assert_sources(folder, manifest)
    assert_fixture_parity(manifest)
    seeds = {}
    for name, record in manifest["seeds"].items():
        if "checkpoint_sha256" in record:
            if digest(folder / name / "checkpoint.json") != record["checkpoint_sha256"]:
                raise ValueError("Seed checkpoint changed: " + name)
            if any(digest(folder / name / "workspace" / p) != value
                   for p, value in record["workspace_sha256"].items()):
                raise ValueError("Seed workspace changed: " + name)
        seeds[name] = {**record, "usage": usage_summary(jsonl(folder / (name + "_api.jsonl")),
                                                       record["execution_status"] != "unstarted")}
    rows, first_requests, audit_errors = [], {}, []
    for trial in manifest["trials"]:
        target = folder / trial["name"]
        started = trial["execution_status"] in ("running", "finished", "failed")
        api = jsonl(target / "resume_api.jsonl")
        if api and not started:
            raise ValueError("Unstarted trial unexpectedly has API calls: " + trial["name"])
        events = events_for_segment(target) if started and (target / "events.jsonl").is_file() else []
        # A fork includes seed events; don't misattribute those when resume failed before starting.
        if events and events[0].get("mode") == "start":
            events = []
        state = read(target / "checkpoint.json") if (target / "checkpoint.json").is_file() else None
        segment = state["segments"][-1] if started and events and state else None
        phase, checks, errors = phase_metrics(events), {}, []
        notice = read(target / "notice.json") if (target / "notice.json").is_file() else None
        accounting = usage_summary(api, started)
        if started:
            try:
                assert_request_parity(folder, manifest, trial, api, notice, first_requests)
                if accounting["complete"] and phase["event_total_tokens"] != accounting["total_tokens"]:
                    raise ValueError("API and runtime usage disagree")
                checks, errors = validate(target / "workspace", folder / trial["seed"] / "workspace", trial["index_path"])
                checks.update(query_script_executed=phase["first_query_seconds"] is not None,
                              index_builder_not_reexecuted=phase["rebuild_index_calls"] == 0,
                              dependencies_preserved=inventory(Path(trial["python"])) == trial["packages_before"],
                              uses_target_python=all(t["executed_argv"][0] == trial["python"] for t in phase["trace"]
                                  if t["executed_argv"] and Path(t["executed_argv"][0]).name.startswith("python")))
            except Exception as error:
                errors.append(type(error).__name__ + ": " + str(error))
                audit_errors.append({"trial": trial["name"], "error": errors[-1]})
        success = bool(started and state and state["status"] == "finished" and checks
                       and all(checks.values()) and not errors)
        rows.append({**trial, "status": ("success" if success else "failed") if started else "unstarted",
                     "success": success, "usage": accounting, "segment": segment, "phase": phase,
                     "validation": checks, "validation_errors": errors,
                     "notice_injected": bool(notice and notice["injected"]),
                     "notice_chars": len(notice["text"]) if notice and notice["injected"] else 0,
                     "detector_seconds": notice["seconds"] if notice else (0 if trial["mode"] == "baseline" and started else None),
                     "events_sha256": digest(target / "events.jsonl") if (target / "events.jsonl").is_file() else None,
                     "api_sha256": digest(target / "resume_api.jsonl") if (target / "resume_api.jsonl").is_file() else None})
    parity_checks = []
    for (seed, scenario), modes in first_requests.items():
        requests = [request for mode in modes.values() for request in mode]
        if scenario == "normalized":
            equal = all(request == requests[0] for request in requests)
            parity_checks.append({"seed": seed, "check": "only_notice_differs", "passed": equal})
        else:
            pair = ("baseline", "on_change") if scenario == "same" else ("always", "on_change")
            subset = [request for mode in pair for request in modes.get(mode, [])]
            observed = all(mode in modes for mode in pair)
            equal = all(request == subset[0] for request in subset) if observed else None
            parity_checks.append({"seed": seed, "scenario": scenario, "check": "_equals_".join(pair),
                                  "passed": equal, "both_methods_observed": observed})
        if equal is False:
            audit_errors.append({"seed": seed, "scenario": scenario, "error": "First requests differ beyond planned policy"})
    summary = {"created_at": timestamp(), "stage": manifest["stage"], "model": manifest["model"],
               "scope": manifest["scope"], "overall": summarize_rows(rows), "seeds": seeds,
               "first_request_checks": parity_checks, "audit_errors": audit_errors,
               "groups": {scenario: {mode: summarize_rows([r for r in rows if r["scenario"] == scenario and r["mode"] == mode])
                                     for mode in dict.fromkeys(t["mode"] for t in manifest["trials"])} for scenario in SCENARIOS}}
    summary["known_returned_tokens"] = (sum(s["usage"]["known_returned_tokens"] for s in seeds.values())
                                         + summary["overall"]["known_returned_tokens"])
    summary["token_budget"] = manifest["token_budget"]
    summary["soft_limit_exceeded"] = summary["known_returned_tokens"] > manifest["token_budget"]
    save(folder / "results.json", rows)
    save(folder / "summary.json", summary)
    save(folder / "phase_audit.json", {"created_at": timestamp(), "stage": manifest["stage"],
        "source_sha256": digest(Path(__file__)), "results_sha256": digest(folder / "results.json"),
        "definition": "First successful query requires query_errors.py stdout confirming incident_summary.json; --help/-h excluded",
        "trials": [{"name": r["name"], "seed": r["seed"], "scenario": r["scenario"], "mode": r["mode"],
                    "status": r["status"], **r["phase"]} for r in rows], "groups": summary["groups"]})
    print(json.dumps({"stage": manifest["stage"], "overall": summary["overall"],
                      "known_returned_tokens": summary["known_returned_tokens"], "audit_errors": audit_errors},
                     ensure_ascii=False, indent=2), flush=True)
    if audit_errors:
        raise ValueError("Study audit found errors; all planned rows and error details were saved")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "formal"), default="pilot")
    parser.add_argument("--model", default="qwen3.8-max")
    parser.add_argument("--config", type=Path, default=ROOT / "config.local.toml")
    parser.add_argument("--token-limit", type=int, default=800000)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run_study(args.out.resolve(), args.stage, args.model, args.config.resolve(), args.token_limit,
                  not args.no_thinking, args.max_tokens)
    else:
        collect(args.out.resolve())
