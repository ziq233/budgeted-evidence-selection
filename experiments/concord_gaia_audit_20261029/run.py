"""Frozen native GAIA2 opportunity audit; explicitly not a Concord score run."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import time

from agentip.config import ROOT, load_config
from experiments.concord_gaia_audit_20261029.transport import Ledger, LedgerEngine, dump

MODULE = Path(__file__).resolve().parent
READINESS = ROOT / "runs/concord-gaia-readiness-20261029"
UPSTREAM = ROOT / "reproductions/are-20261026/upstream"
FILESYSTEM = ROOT / "data/concord-gaia-audit-20261029/filesystem/demo_filesystem"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_paths():
    return [MODULE / name for name in (
        "run.py", "batch.py", "transport.py", "runtime_support.py", "asset_guard.py",
    )] + [ROOT / "agentip/config.py", ROOT / "agentip/model.py",
          ROOT / "experiments/concord_migration/transport.py"]


def prepare(output):
    config = load_config()
    config.require_model()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists():
        raise FileExistsError("Refusing to replace frozen protocol")
    selection = json.loads((READINESS / "selected-files.json").read_text())
    readiness = json.loads((READINESS / "summary.json").read_text())
    commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != readiness["are_source_commit"]:
        raise ValueError("ARE revision changed")
    tracked_diff = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "diff", "HEAD", "--"], text=True
    )
    if tracked_diff:
        raise ValueError("Pinned upstream has tracked changes")
    protocol = {
        "stage": "native_environment_and_opportunity_audit",
        "is_official_concord_baseline": False,
        "purpose": "Check real native dynamic runs and original grading before asserting an optimization problem or a safe Concord source contract.",
        "created_time_ns": time.time_ns(), "model": config.model,
        "endpoint_sha256": hashlib.sha256(config.base_url.encode()).hexdigest(),
        "config_sha256": sha(ROOT / "config.local.toml"),
        "temperature": 0, "enable_thinking": False, "max_output_tokens": 16384,
        "clock": "native measured, original event timing and native wait fast-forward",
        "native_limits": "scenario nb_turns, 80 iterations per turn, native 1800/420 second limits",
        "format_retry": "unmodified native behavior; all API attempts are accounted",
        "provider_compatibility": "Native agent JSON boolean conversion applies only to agent text; online judge verdict case is preserved for its original case-sensitive parser.",
        "transport_error": "fatal latch, stop environment, no retry or provider fallback",
        "missing_resource": "fail actual access; preserve metadata and selected task",
        "judge": "original online GraphPerEventJudge with the same explicit model",
        "cost": "agent + online judge + all other actual model calls, including failed attempts; usage unavailable remains unknown",
        "source_commit": commit,
        "selection_manifest_sha256": sha(READINESS / "selected-files.json"),
        "resource_manifest_sha256": sha(READINESS / "filesystem-download.json"),
        "tasks": selection["records"],
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()},
        "max_tokens_per_task_guard": 12_000_000,
        "max_requests_per_task_guard": 2400,
        "interpretation": {
            "no_gold_in_agent": "Only the unmodified native agent builds model history. Judge prompts have a separate engine and role ledger. Sidecar observations never enter agent inputs.",
            "no_added_steps": "No extra summary, artificial read, delay, event or user turn.",
            "no_selection_after_results": "All twelve are retained; first task is plumbing preflight, remaining tasks follow the same frozen configuration if plumbing is valid.",
            "source_version": "Sidecar completed-call ordering is non-atomic and cannot establish semantic staleness or a safe online Concord adapter.",
            "not_evidence_of_algorithm_failure": "Any resource, judge, interface, or model integration failure is recorded separately from native task failure.",
        },
    }
    dump(output / "protocol.json", protocol)
    for name, expected in protocol["code_sha256"].items():
        target = output / "frozen_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError("Frozen source already exists: " + name)
        target.write_bytes((ROOT / name).read_bytes())
        if sha(target) != expected:
            raise ValueError("Source changed during protocol freeze: " + name)
    print(json.dumps({"prepared": str(output), "tasks": len(protocol["tasks"]),
                      "model": config.model, "stage": protocol["stage"]}))


def verify(output):
    protocol = json.loads((output / "protocol.json").read_text())
    config = load_config()
    config.require_model()
    if sha(ROOT / "config.local.toml") != protocol["config_sha256"]:
        raise ValueError("Configuration changed after freeze")
    for name, expected in protocol["code_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Source changed after freeze: " + name)
    commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != protocol["source_commit"]:
        raise ValueError("Pinned ARE revision changed after freeze")
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "diff", "HEAD", "--"]):
        raise ValueError("Pinned upstream changed after freeze")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("PYTHONHASHSEED=0 must be set before starting Python")
    if Path(os.environ.get("DEMO_FS_PATH", "")).resolve() != FILESYSTEM:
        raise ValueError("DEMO_FS_PATH must point to the verified pinned filesystem")
    for filename, key in (("selected-files.json", "selection_manifest_sha256"),
                          ("filesystem-download.json", "resource_manifest_sha256")):
        if sha(READINESS / filename) != protocol[key]:
            raise ValueError("Frozen manifest changed: " + filename)
    return config, protocol


def run_one(output, index):
    config, protocol = verify(output)
    selected = protocol["tasks"][index]
    source = ROOT / selected["path"]
    if sha(source) != selected["sha256"]:
        raise ValueError("Original scenario bytes changed")
    trial = output / f"{index:02d}-{selected['id']}"
    trial.mkdir(exist_ok=False)
    logging.basicConfig(filename=trial / "native.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from experiments.concord_gaia_audit_20261029.asset_guard import strict_asset_guard
    from experiments.concord_gaia_audit_20261029.runtime_support import (
        CompletedCallObserver, build_native_runner, build_runner_config,
        load_original_scenario, require_exported_trace, result_payload,
    )
    ledger = Ledger(trial, config,
                    max_tokens=protocol["max_tokens_per_task_guard"],
                    max_requests=protocol["max_requests_per_task_guard"])
    observer = CompletedCallObserver(trial / "completed_calls.jsonl")
    ledger.on_failure = lambda reason: observer.stop_for_external_failure(RuntimeError(reason))
    agent = LedgerEngine(config, ledger, "agent", max_output=protocol["max_output_tokens"])
    judge = LedgerEngine(config, ledger, "online_judge", max_output=protocol["max_output_tokens"])
    for engine in (agent, judge):
        engine.context = {"task_id": selected["id"], "phase": "preprocess"}
    agent.before_request = lambda messages: agent.context.update(
        completed_call_sequence=observer.sequence
    )
    zero_length_events = []
    started = time.perf_counter()
    record = {"task_id": selected["id"], "index": index,
              "stage": protocol["stage"], "is_concord_result": False,
              "protocol_sha256": sha(output / "protocol.json")}
    cleanup_attempted = False

    def finish_observer():
        nonlocal cleanup_attempted
        if not cleanup_attempted:
            cleanup_attempted = True
            observer.finish()

    try:
        with ExitStack() as lifecycle:
            asset_audit = lifecycle.enter_context(strict_asset_guard(
                READINESS / "filesystem-download.json", on_failure=ledger.fail,
                on_zero_length=zero_length_events.append,
            ))
            # Reverse exit order: finish/join native threads before removing guards.
            lifecycle.callback(finish_observer)
            runner_config = build_runner_config(
                model=agent.model_name, judge_model=judge.model_name, output_dir=trial,
            )
            scenario = load_original_scenario(
                source.read_text(), config=runner_config, judge_engine=judge,
            )
            record["preprocess_seconds"] = time.perf_counter() - started
            for engine in (agent, judge):
                engine.context["phase"] = "live_native_run"
            result = build_native_runner(agent, observer=observer).run(runner_config, scenario)
            record["native_result"] = result_payload(result)
            trace = require_exported_trace(result)
            record["trace_sha256"] = sha(trace)
            if ledger.failure or observer.failure:
                record["status"] = "infrastructure_or_instrumentation_failure"
            elif result.exception:
                record["status"] = "native_run_exception"
            else:
                record["status"] = "completed"
            record["asset_access_audit"] = asset_audit.events
    except Exception as error:
        record["status"] = "infrastructure_or_instrumentation_failure"
        record["exception_type"] = type(error).__name__
        record["exception_message"] = config.redact(str(error))
        logging.exception("Audit run stopped")
    finally:
        try:
            finish_observer()
        except Exception as error:
            record["status"] = "infrastructure_or_instrumentation_failure"
            record["cleanup_exception"] = config.redact(type(error).__name__ + ": " + str(error))
            logging.exception("Native cleanup failed")
        if ledger.failure or observer.failure:
            record["status"] = "infrastructure_or_instrumentation_failure"
        ledger.persist()
        record["wall_seconds_including_setup_and_cleanup"] = time.perf_counter() - started
        record["observer_failure"] = observer.failure
        record["ledger_failure"] = ledger.failure
        record["agent_logs_path"] = str(observer.agent_log_path.resolve())
        record["agent_logs_sha256"] = sha(observer.agent_log_path)
        record["published_zero_length_accesses"] = zero_length_events
        dump(trial / "result.json", record)
    print(json.dumps({"index": index, "status": record["status"],
                      "native_success": record.get("native_result", {}).get("success"),
                      "tokens": sum(v["total_tokens"] for v in ledger.totals.values()),
                      "requests": ledger.attempts, "trial": str(trial)}))
    if record["status"] != "completed":
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        prepare(output)
    else:
        if args.index is None or not 0 <= args.index < 12:
            parser.error("run requires an index from 0 through 11")
        run_one(output, args.index)


if __name__ == "__main__":
    main()
