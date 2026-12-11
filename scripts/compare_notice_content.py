"""Relocated-index notice-content ablation; two new seeds and 16 resumes.

Reuses the frozen timing study's transport, runtime, and collector. No retries,
model fallback, changes to old evidence, or mutation of imported module globals.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp
from scripts.compare_brief_notice import COMMON_NOTICE, assert_sources
from scripts.compare_environment_resume import digest, inventory, read, save
from scripts.compare_log_resume import EXAMPLES, INPUTS, NEW_INDEX, OLD_INDEX, measured_notice
from scripts.compare_notice_policy import (
    PolicyClient, assert_fixture_parity, assert_seed, collect as collect_policy,
    jsonl, source_files as policy_source_files, usage_summary,
)

MODES = ("baseline", "path_only", "path_hash", "legacy_full")
MODEL = "qwen3.8-max-0902"
HASH_SENTENCE = "索引内容的 SHA-256 与暂停点一致。"
EVIDENCE_KEYS = ("index_sha256", "current_index", "candidates", "query_script_unchanged",
                 "declares_db_option", "database_rows_read")


def render_notice(variant, evidence, legacy_text):
    if variant not in MODES[1:]:
        raise ValueError("Only notice variants have notice text")
    current = evidence["current_index"]
    if current != NEW_INDEX:
        raise ValueError("Content ablation requires the declared relocated index path")
    path = f"恢复检查：旧路径 {OLD_INDEX} 不存在；索引现位于 {current}。"
    return {"path_only": path, "path_hash": path + HASH_SENTENCE, "legacy_full": legacy_text}[variant]


def trial_plan():
    trials = []
    for seed_index in range(2):
        for repeat in (1, 2):
            block = seed_index * 2 + repeat - 1
            order = MODES[block:] + MODES[:block]
            for position, mode in enumerate(order):
                trials.append({"name": f"seed-{seed_index + 1}-relocated-r{repeat}-{mode}",
                    "seed": f"seed-{seed_index + 1}", "scenario": "relocated", "repeat": repeat,
                    "block": block, "position_in_block": position, "mode": mode,
                    "index_path": NEW_INDEX, "execution_status": "unstarted"})
    return trials


class ContentClient(PolicyClient):
    def __init__(self, config, api_path, budget, variant="baseline", context=None):
        if variant not in MODES or (variant != "baseline" and context is None):
            raise ValueError("Invalid content variant or missing detector context")
        # Disable the parent's timing intervention; this subclass owns text injection.
        super().__init__(config, api_path, budget, policy="baseline", context=None, max_tokens=8192)
        self.variant, self.content_context = variant, context

    def payload(self, messages, tools):
        if self.content_context is not None and not self.notice_done:
            if messages[-1] != {"role": "user", "content": COMMON_NOTICE}:
                raise ValueError("Unexpected resume message; refusing notice injection")
            if self.variant != "baseline":
                legacy, evidence = measured_notice(*self.content_context)
                text = render_notice(self.variant, evidence, legacy)
                messages[-1]["content"] += "\n" + text
                save(self.content_context[1].parent / "notice.json", {
                    "policy": self.variant, "variant": self.variant, "text": text,
                    "legacy_text": legacy, "injected": True, **evidence})
            self.notice_done = True
        return super().payload(messages, tools)


def source_files():
    return list(dict.fromkeys([*policy_source_files(), Path(__file__).resolve(),
        ROOT / "tests/test_notice_content.py", ROOT / "docs/notice-content-plan-20260926.md"]))


def text_digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def audit_content(folder):
    """Audit actual text and requests without substituting any study results."""
    manifest = read(folder / "manifest.json")
    trials, errors, normalized, evidence_groups = [], [], {}, {}
    for trial in manifest["trials"]:
        target = folder / trial["name"]
        api = jsonl(target / "resume_api.jsonl")
        notice = read(target / "notice.json") if (target / "notice.json").is_file() else None
        record = {"name": trial["name"], "mode": trial["mode"], "execution_status": trial["execution_status"],
                  "api_requests_observed": len(api), "notice_observed": notice is not None,
                  "audit_status": "not_observed", "audit_detector_seconds": None}
        try:
            if trial["mode"] == "baseline":
                if notice is not None:
                    raise ValueError("Baseline must not execute the notification detector")
            elif notice is not None:
                # This second, read-only probe verifies the record after the run. Its
                # timing is reported here, never as the notification's detector cost.
                legacy, evidence = measured_notice(folder / trial["seed"] / "workspace", target / "workspace")
                expected = render_notice(trial["mode"], evidence, legacy)
                if (notice["variant"] != trial["mode"] or notice["policy"] != trial["mode"]
                        or notice["text"] != expected or notice["legacy_text"] != legacy or notice["injected"] is not True):
                    raise ValueError("Recorded notice differs from the frozen variant text")
                if any(notice[key] != evidence[key] for key in EVIDENCE_KEYS):
                    raise ValueError("Recorded detector evidence differs from the preserved files")
                if evidence["database_rows_read"] != 0:
                    raise ValueError("Detector read database records")
                only = render_notice("path_only", evidence, legacy)
                hashed = render_notice("path_hash", evidence, legacy)
                if hashed != only + HASH_SENTENCE:
                    raise ValueError("Primary variants differ by more than the one integrity sentence")
                record.update(text_sha256=text_digest(expected), text=expected,
                              audit_detector_seconds=evidence["seconds"], audit_status="verified")
                stable = {key: notice[key] for key in EVIDENCE_KEYS}
                evidence_groups.setdefault(trial["seed"], []).append(stable)
            if api:
                if trial["mode"] != "baseline" and notice is None:
                    raise ValueError("A notification request has no measured notice record")
                seed_state = read(folder / trial["seed"] / "checkpoint.json")
                first = deepcopy(api[0]["request"])
                expected = COMMON_NOTICE + ("\n" + notice["text"] if notice else "")
                if (first["messages"][:-1] != seed_state["messages"]
                        or first["messages"][-1] != {"role": "user", "content": expected}):
                    raise ValueError("Initial history differs beyond the intended notice")
                if notice and any(sum(str(m.get("content", "")).count(notice["text"])
                                      for m in call["request"]["messages"]) != 1 for call in api):
                    raise ValueError("Notice is missing or duplicated in request history")
                first["messages"][-1]["content"] = COMMON_NOTICE
                normalized.setdefault(trial["seed"], []).append(first)
                record["audit_status"] = "verified"
        except Exception as error:
            record["audit_status"] = "failed"
            record["error"] = type(error).__name__ + ": " + str(error)
            errors.append({"trial": trial["name"], "error": record["error"]})
        trials.append(record)
    for seed, requests in normalized.items():
        if any(request != requests[0] for request in requests):
            errors.append({"seed": seed, "error": "Normalized first requests differ"})
    for seed, evidence in evidence_groups.items():
        if any(item != evidence[0] for item in evidence):
            errors.append({"seed": seed, "error": "Notice groups have different detector evidence"})
    audit = {"created_at": timestamp(), "source_sha256": digest(Path(__file__)),
             "study": "notice_content_ablation", "trials": trials, "errors": errors,
             "observed_first_requests_normalized_equal": not any("seed" in error for error in errors),
             "accounting_note": "The frozen collector also emits an empty same group and unobserved (null) always/on_change parity checks; only relocated and the actual four mode names apply to this study.",
             "detector_note": "All notice arms execute the same original detector, including SHA-256; audit probe seconds above are separate from notification detector_seconds.",
             "scope_note": "Four observations per arm share two independently generated checkpoints of one task; no generalization or significance claim."}
    save(folder / "content_audit.json", audit)
    return audit


def collect(folder):
    failure, summary = None, None
    try:
        summary = collect_policy(folder)
    except Exception as error:
        failure = error
    audit = audit_content(folder)
    if failure is not None:
        audit["collector_error"] = {"type": type(failure).__name__, "error": str(failure)}
        save(folder / "content_audit.json", audit)
        raise failure
    if audit["errors"]:
        raise ValueError("Content audit failed; details and all available trial records were preserved")
    return summary


def run_study(folder, config_path=ROOT / "config.local.toml", token_limit=360000):
    folder = folder.resolve()
    config = replace(load_config(config_path), model=MODEL, enable_thinking=True, max_rounds=14)
    config.require_model()
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError("Token limit must be a positive integer")
    folder.mkdir(parents=True, exist_ok=False)
    budget = {"used": 0, "limit": token_limit}
    manifest = {"created_at": timestamp(), "stage": "formal", "study": "notice_content_ablation",
        "model": config.public_model(), "temperature": 0, "max_tokens": 8192, "max_rounds": 14,
        "token_budget": token_limit, "token_budget_type": "soft; checked before each request, final request can overshoot",
        "scope": "One relocated-index task; two new model-generated checkpoints; two repeats per four text variants",
        "scenarios": ["relocated"], "modes": list(MODES), "primary_contrast": "path_hash versus path_only",
        "path_notice_template": f"恢复检查：旧路径 {OLD_INDEX} 不存在；索引现位于 {NEW_INDEX}。",
        "integrity_sentence": HASH_SENTENCE, "legacy_full_source": "scripts.compare_log_resume.measured_notice",
        "no_retries_or_model_fallback": True, "source_sha256": {},
        "seeds": {name: {"execution_status": "unstarted"} for name in ("seed-1", "seed-2")},
        "trials": trial_plan()}
    save(folder / "manifest.json", manifest)
    active, collection_attempted = None, False
    try:
        for source in source_files():
            name = source.relative_to(ROOT)
            target = folder / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest["source_sha256"][str(name)] = digest(source)
        save(folder / "manifest.json", manifest)
        for name, record in manifest["seeds"].items():
            active = ("seed", name)
            python = folder / (name + "-venv") / "bin/python"
            venv.EnvBuilder(with_pip=True).create(python.parent.parent)
            record.update(python=str(python), packages_before=inventory(python), execution_status="running")
            save(folder / "manifest.json", manifest)
            assert_sources(folder, manifest)
            print("Starting " + name, flush=True)
            client = ContentClient(config, folder / (name + "_api.jsonl"), budget)
            Experiment(config, runs=folder, client=client).start(name, python, (EXAMPLES / "task.md").read_text(),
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
            (workspace / NEW_INDEX).parent.mkdir(parents=True)
            shutil.move(workspace / OLD_INDEX, workspace / NEW_INDEX)
            python = workspace.parent / "venv/bin/python"
            venv.EnvBuilder(with_pip=True).create(python.parent.parent)
            packages = inventory(python)
            if packages != manifest["seeds"][trial["seed"]]["packages_before"]:
                raise ValueError("Seed and trial dependency inventories differ")
            trial.update(python=str(python), packages_before=packages, execution_status="prepared",
                         initial_sha256={p: digest(workspace / p) for p in (*INPUTS, NEW_INDEX)})
            save(folder / "manifest.json", manifest)
        assert_fixture_parity(manifest)
        for trial in manifest["trials"]:
            active = ("trial", trial["name"])
            target, python = folder / trial["name"], Path(trial["python"])
            assert_sources(folder, manifest)
            if inventory(python) != trial["packages_before"]:
                raise ValueError("Trial dependencies changed before execution")
            if any(digest(target / "workspace" / p) != wanted for p, wanted in trial["initial_sha256"].items()):
                raise ValueError("Trial files changed before execution")
            trial.update(execution_status="running", started_at=timestamp())
            save(folder / "manifest.json", manifest)
            context = (folder / trial["seed"] / "workspace", target / "workspace")
            client = ContentClient(config, target / "resume_api.jsonl", budget, trial["mode"], context)
            print("Starting " + trial["name"], flush=True)
            Experiment(config, runs=folder, client=client).resume(trial["name"], python, "baseline")
            trial.update(execution_status="finished", ended_at=timestamp())
            save(folder / "manifest.json", manifest)
            print(f"Finished {trial['name']}; returned tokens={budget['used']}", flush=True)
        active = None
        manifest.update(execution_status="finished", known_returned_tokens=budget["used"],
                        soft_limit_exceeded=budget["used"] > token_limit)
        save(folder / "manifest.json", manifest)
        collection_attempted = True
        collect(folder)
    except Exception as error:
        interruption = {"at": timestamp(), "active": active, "known_returned_tokens": budget["used"],
                        "soft_limit_exceeded": budget["used"] > token_limit,
                        "error_type": type(error).__name__, "error": config.redact(str(error))}
        manifest.update(execution_status="interrupted", known_returned_tokens=budget["used"],
                        soft_limit_exceeded=budget["used"] > token_limit)
        if active and active[0] == "seed":
            manifest["seeds"][active[1]]["execution_status"] = "failed"
        elif active and active[0] == "trial":
            next(t for t in manifest["trials"] if t["name"] == active[1])["execution_status"] = "failed"
        save(folder / "manifest.json", manifest)
        save(folder / "interrupted.json", interruption)
        if not collection_attempted:
            try:
                collect(folder)
            except Exception as audit_error:
                interruption["collection_error"] = config.redact(str(audit_error))
                save(folder / "interrupted.json", interruption)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.local.toml")
    parser.add_argument("--token-limit", type=int, default=360000)
    args = parser.parse_args()
    if args.action == "run":
        run_study(args.out, args.config.resolve(), args.token_limit)
    else:
        collect(args.out.resolve())
