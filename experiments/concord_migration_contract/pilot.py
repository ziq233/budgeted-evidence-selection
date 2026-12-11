"""Frozen six-cell Concord migration with the approved common prompt correction.

prepare is offline; run is one-shot and aborts the batch on the first error.
No API response is produced by preparation or by the tests in this package.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "reproductions/concord-migration-contract-20261013/upstream"
BENCH = UPSTREAM / "bench"
REPRO = ROOT / "reproductions/concord-migration-contract-20261013"
DEFAULT_OUTPUT = ROOT / "runs/concord-migration-contract-20261013"
TASKS = ("hotpotqa-01", "hotpotqa-02")
POLICIES = ("raw", "block_context", "git")

# The provider and local dataset must not load another project environment.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(UPSTREAM / "src"), str(BENCH)]

from agentip.config import load_config
from experiments.concord_migration.transport import Budget, StrictProvider, canonical
from qa_agent.driver import load_hotpot_instance, load_pioneer_instance, result_to_dict, run_instance
from qa_agent.eval_pioneer import exact_match, token_f1
from qa_agent.race import RaceController, load_race_patches


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def read(path):
    return json.loads(Path(path).read_text())


def tree_hashes(root):
    root = Path(root)
    found = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Frozen tree contains a symlink")
        if path.is_file():
            found[path.relative_to(root).as_posix()] = sha(path)
    return found


def check_hashes(root, expected):
    actual = tree_hashes(root)
    if actual != expected:
        changed = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
        raise ValueError("Frozen tree changed: " + ", ".join(changed))


def verify_upstream():
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in {"qa_agent", "block_context"} and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(UPSTREAM):
                raise ValueError("Official module imported outside the adapted copy: " + name)
    manifest = read(UPSTREAM.parent / "source-manifest.json")
    expected = {name: item["sha256"] for name, item in manifest["files"].items()}
    check_hashes(UPSTREAM, expected)
    return manifest["commit"], expected


def dependency_versions():
    return dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))


class StopOnToolError:
    """Latch exceptions swallowed by the official loop before its next API call.

    Explicit Diff freshness / maximum-tool feedback remains official behavior.
    Python tool exceptions instead abort; this declared adaptation never retries.
    """
    def __init__(self, registry):
        self.registry = registry
        self.failure = None

    def __getattr__(self, name):
        return getattr(self.registry, name)

    def execute(self, name, arguments):
        self.check()
        try:
            return self.registry.execute(name, arguments)
        except Exception as exc:
            self.failure = (type(exc).__name__, str(exc))
            raise

    def check(self):
        if self.failure is not None:
            raise RuntimeError("Official tool raised " + ": ".join(self.failure))


def prepare(output):
    config = load_config()
    config.require_model()
    commit, official_hashes = verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    (output / "fixtures").mkdir()
    records = read(BENCH / "pioneer_augmented.json")["hotpotqa"]
    if tuple(r["id"] for r in records[:2]) != TASKS:
        raise ValueError("The fixed first two original tasks changed")
    prepared = {}
    for task_id in TASKS:
        fixture = output / "fixtures" / task_id
        fixture.mkdir()
        bundle = load_pioneer_instance(
            task_id, bench_root=BENCH,
            pioneer_path=BENCH / "pioneer_augmented.json",
            cache_dir=output / "preparation" / task_id,
            opaque_doc_ids=True, max_grep_per_event=None, max_tool_calls_per_event=1,
        )
        shutil.copytree(bundle.instance_root, fixture / "pristine")
        race = RaceController(load_race_patches(BENCH / "patch_candidate_augmented.json", task_id), delay_steps=0)
        receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
        if any(r["status"] not in {"mutated", "superseded"} for r in receipts):
            raise ValueError("Unexpected official A-side patch status")
        shutil.copytree(bundle.instance_root, fixture / "mutated")
        save(fixture / "record.json", bundle.metadata)
        save(fixture / "a-side-receipts.json", receipts)
        prepared[task_id] = {
            "question": bundle.question, "gold_answer": bundle.gold_answer,
            "a_side_receipts": receipts,
            "pristine_hashes": tree_hashes(fixture / "pristine"),
            "mutated_hashes": tree_hashes(fixture / "mutated"),
            "generation_after_a_side": race.generation,
        }
    trials = [{"task_id": t, "policy": p, "trial_id": t + "--" + p} for t in TASKS for p in POLICIES]
    random.Random(20261013).shuffle(trials)
    source_paths = sorted((ROOT / "experiments/concord_migration_contract").glob("*.py"))
    source_paths += [ROOT / "agentip/config.py", ROOT / "agentip/model.py", REPRO / "requirements.lock.txt", ROOT / "experiments/concord_migration/transport.py", REPRO / "applied-tool-contract.patch", REPRO / "source-manifest.json"]
    protocol = {
        "schema": "concord-migration-contract-v1", "prepared_at": stamp(),
        "adaptation": "Approved common tool-contract clarification only; official loop, tools and race unchanged",
        "parent_protocol_sha256": sha(ROOT / "runs/concord-migration-20261013/protocol.json"),
        "patch_sha256": sha(REPRO / "applied-tool-contract.patch"),
        "upstream_commit": commit, "tasks": list(TASKS), "policies": list(POLICIES),
        "task_selection": "First two original numeric pioneer IDs; selected before live results",
        "trial_order_seed": 20261013, "trials": trials,
        "model": config.model, "base_url": config.base_url,
        "timeout_seconds": config.timeout_seconds, "enable_thinking": False,
        "configuration_enable_thinking": config.enable_thinking,
        "thinking_override": "All three arms explicitly send enable_thinking=false; existing config is unchanged",
        "temperature": 0, "parallel_tool_calls": False, "stream": False,
        "max_response_tokens": 1200, "max_requests_per_trial": 40,
        "max_requests": 240, "budget_guard": 200000,
        "budget_rule": "Stop before request when reported total + payload UTF-8 bytes + 4096 exceeds guard; estimate, not provider billing hard limit",
        "max_events": 30, "opaque_doc_ids": True, "max_grep_per_event": None,
        "max_tool_calls_per_event": 1, "race_delay_steps": 0,
        "scoring": ["official exact_match", "official token_f1"],
        "optional_review": "Independent Codex semantic review with policy and tokens hidden; no external judge API",
        "history_regime": "Original Concord projection; immutable source trace retained, model-visible tool history may change",
        "stop_rule": "Abort entire batch on HTTP/protocol/accounting/tool exception, changed input/code/config, request/token guard, max_events or no_tool_calls; never rerun automatically",
        "official_requery_retained": "Race premature-answer interception and Diff freshness gate retained and all requests counted",
        "known_original_fixture_overlap": "hotpotqa-02 ev-02-c is superseded by ev-02-a; retain original candidates and receipts",
        "prepared_tasks": prepared, "fixture_hashes": tree_hashes(output / "fixtures"),
        "source_hashes": {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths},
        "adapted_upstream_hashes": official_hashes, "config_sha256": sha(ROOT / "config.local.toml"),
        "python_version": platform.python_version(), "dependencies": dependency_versions(),
    }
    save(output / "protocol.json", protocol)
    digest = sha(output / "protocol.json")
    (output / "protocol.sha256").write_text(digest + "\n")
    save(output / "preflight.json", {"status": "prepared_no_model_calls", "prepared_at": stamp(),
         "protocol_sha256": digest, "trial_count": len(trials), "adapted_upstream_files_verified": len(official_hashes)})
    print(json.dumps({"status": "prepared", "trials": len(trials), "model": config.model,
                      "max_provider_tokens_guard": protocol["budget_guard"], "protocol_sha256": digest}))


def validate_freeze(output, protocol, digest, *, all_inputs):
    if sha(output / "protocol.json") != digest:
        raise ValueError("Frozen protocol changed")
    if sha(ROOT / "config.local.toml") != protocol["config_sha256"]:
        raise ValueError("Configuration changed after freeze")
    for name, expected in protocol["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen source changed: " + name)
    for name, expected in protocol["adapted_upstream_hashes"].items():
        if sha(UPSTREAM / name) != expected:
            raise ValueError("Adapted upstream source changed: " + name)
    if all_inputs:
        check_hashes(output / "fixtures", protocol["fixture_hashes"])
        if dependency_versions() != protocol["dependencies"] or platform.python_version() != protocol["python_version"]:
            raise ValueError("Execution environment changed after freeze")


def run(output):
    protocol = read(output / "protocol.json")
    digest = (output / "protocol.sha256").read_text().strip()
    validate_freeze(output, protocol, digest, all_inputs=True)
    config = load_config()
    # Refuse reruns even if a previous launch failed before receiving a response.
    (output / "started.json").open("x").write(json.dumps({"started_at": stamp(), "protocol_sha256": digest}) + "\n")
    budget = Budget(output, protocol["budget_guard"], protocol["max_requests"])
    completed = []
    current = None
    trial_dir = None
    race = None
    started = time.monotonic()
    try:
        for current in protocol["trials"]:
            validate_freeze(output, protocol, digest, all_inputs=True)
            trial_dir = output / "trials" / current["trial_id"]
            trial_dir.mkdir(parents=True, exist_ok=False)
            fixture = output / "fixtures" / current["task_id"]
            expected = protocol["prepared_tasks"][current["task_id"]]
            work = trial_dir / "workspace"
            shutil.copytree(fixture / "pristine", work)
            bundle = load_hotpot_instance(work)
            if (bundle.question, bundle.gold_answer) != (expected["question"], expected["gold_answer"]):
                raise ValueError("Task changed in execution workspace")
            race = RaceController(load_race_patches(BENCH / "patch_candidate_augmented.json", current["task_id"]), delay_steps=0)
            receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
            save(trial_dir / "a-side-receipts.json", receipts)
            if canonical(receipts) != canonical(expected["a_side_receipts"]) or race.generation != expected["generation_after_a_side"]:
                raise ValueError("Race preparation differs from frozen fixture")
            check_hashes(work, expected["mutated_hashes"])
            latch = StopOnToolError(bundle.registry)
            bundle.registry = latch

            def before_request():
                latch.check()
                validate_freeze(output, protocol, digest, all_inputs=False)

            provider = StrictProvider(config, protocol, trial_dir, budget, before_request=before_request)
            trial_started = time.monotonic()
            result = run_instance(bundle, provider, policy=current["policy"], max_events=protocol["max_events"], race_controller=race)
            # Save the actual result even if the strict postconditions fail.
            trace = result_to_dict(result, bundle)
            save(trial_dir / "trace.json", trace)
            save(trial_dir / "raw-messages.json", result.messages)
            final_hashes = tree_hashes(work)
            metrics = {
                **current, "question": bundle.question, "gold_answer": bundle.gold_answer,
                "final_answer": result.final_answer, "stop_reason": result.stop_reason,
                "exact_match": exact_match(result.final_answer, bundle.gold_answer),
                "token_f1": token_f1(result.final_answer, bundle.gold_answer),
                "event_count": result.event_count, "tool_call_count": result.tool_call_count,
                "llm_call_count": result.llm_call_count, "resend_answer_count": result.resend_answer_count,
                "prompt_tokens": provider.prompt_tokens, "completion_tokens": provider.completion_tokens,
                "total_tokens": provider.total_tokens, "cached_tokens": provider.cached_tokens,
                "uncached_prompt_tokens": provider.prompt_tokens - provider.cached_tokens,
                "race_applied": race.applied, "final_workspace_equals_pristine": final_hashes == expected["pristine_hashes"],
                "final_workspace_hashes": final_hashes, "elapsed_seconds": time.monotonic() - trial_started,
                "official_control_feedback": [m["content"] for m in result.messages if m.get("role") == "tool" and m.get("content", "").startswith("Error:")],
            }
            save(trial_dir / "metrics.json", metrics)
            latch.check()
            if asdict(provider.usage) != asdict(result.token_usage) or provider.responses != result.llm_call_count:
                raise ValueError("Official loop and provider accounting differ")
            if result.stop_reason != "answer":
                raise RuntimeError("Original task did not complete: " + result.stop_reason)
            if not race.applied or not metrics["final_workspace_equals_pristine"]:
                raise ValueError("Official race did not restore original workspace")
            completed.append(metrics)
            save(output / "progress.json", {"completed": completed, "updated_at": stamp()})
            print(json.dumps({"completed_trial": current["trial_id"], "requests": provider.responses,
                              "tokens": provider.total_tokens, "exact_match": metrics["exact_match"]}), flush=True)
        validate_freeze(output, protocol, digest, all_inputs=True)
        save(output / "summary.json", {"status": "completed", "completed_at": stamp(),
             "elapsed_seconds": time.monotonic() - started, "protocol_sha256": digest, "trials": completed,
             "usage": read(output / "usage.json")})
    except Exception as exc:
        reason = config.redact(type(exc).__name__ + ": " + str(exc))
        budget.stop(reason)
        if trial_dir is not None and race is not None:
            save(trial_dir / "race-at-stop.json", {"events": [asdict(e) for e in race.events],
                 "resend_answer_count": race.resend_answer_count, "generation": race.generation,
                 "applied": race.applied})
        save(output / "failure.json", {"status": "stopped_no_retry", "error": reason,
             "at": stamp(), "trial": current, "completed_trials": len(completed),
             "usage": read(output / "usage.json")})
        raise RuntimeError(reason) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    else:
        run(output)


if __name__ == "__main__":
    main()
