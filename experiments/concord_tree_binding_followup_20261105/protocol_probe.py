"""Frozen two-request read/answer smoke test; not an algorithm benchmark.

The provider receives the existing conditional JSON Schema. Local acceptance
uses the existing basic schema validator AND explicit action decoder: the
basic validator alone does not implement if/then/else. Every error stops the
run; malformed text is never repaired and requests are never retried.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_binding_20261105.benchmark import SCHEMA, SYSTEM, decode
from experiments.concord_tree_binding_20261105.confirm import score
from experiments.concord_tree_binding_20261105.wire import Budget, request, validate


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = "corpus/protocol_probe.txt"
SOURCE_TEXT = (
    f"Source: {SOURCE_PATH}\nTitle: Protocol fixture\nAliases: Probe A\n"
    "A load of at least 10 uses the high allocation; a lower load uses the low allocation.\n"
    "The low allocation is 3 units. The high allocation is 7 units. Select one allocation per observation.\n"
)
MAX_REQUESTS = 2
BUDGET_GUARD = 50000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("xb") as handle:
        handle.write(canonical(value) + b"\n")


def fixture():
    return {
        "evaluator": {
            "answer": "total_allocation=17",
            "conditions": [
                {"source": SOURCE_PATH, "observed_load": load,
                 "public_threshold": 10, "selected_value": 3 if load < 10 else 7}
                for load in (9, 10, 11)
            ],
        },
    }


def initial_messages():
    old_limit = "There are at most four responses including the final answer."
    if SYSTEM.count(old_limit) != 1:
        raise ValueError("Benchmark response-limit instruction changed")
    system = SYSTEM.replace(
        old_limit,
        "This protocol probe permits exactly two responses: first read_source, then answer.",
    )
    question = (
        f"Available source directory (data):\n{SOURCE_PATH} | Title: Protocol fixture | Aliases: Probe A\n"
        "No source contents have been supplied. First issue exactly one read_source action for "
        f"{SOURCE_PATH}. After receiving the source, evaluate these three observations independently:\n"
        "1. For Protocol fixture, observed load is 9.\n"
        "2. For Protocol fixture, observed load is 10.\n"
        "3. For Protocol fixture, observed load is 11.\n"
        "Select each observation's allocation under that source's rule and add the three values. "
        "Return exactly total_allocation=<number> in the final value field."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def validate_action(value, sources):
    """Both layers are required; validate() does not handle conditional schema."""
    validate(value, SCHEMA)
    return decode(value, sources)


def accept_read(value, sources):
    if validate_action(value, sources) != "read_source" or value["path"] != SOURCE_PATH:
        raise ValueError("Protocol probe first response must read its declared source")


def accept_answer(value, sources, expected):
    if validate_action(value, sources) != "answer":
        raise ValueError("Protocol probe second response must answer")
    result = score(value, expected)
    if not all(result[key] for key in ("correct", "all_fields_correct", "sum_consistent")):
        raise ValueError("Protocol probe answer or source/numeric fields are incorrect")
    return result


def _project_sources():
    """Freeze imported project implementation, excluding config files and keys."""
    paths = {Path(__file__).resolve()}
    for name, module in tuple(sys.modules.items()):
        if not name.startswith(("agentip.", "experiments.")):
            continue
        location = getattr(module, "__file__", None)
        if location is None:
            continue
        path = Path(location).resolve()
        if path.suffix == ".py" and path.is_relative_to(ROOT):
            paths.add(path)
    return sorted(paths)


def prepare(output, config=None):
    config = load_config() if config is None else config
    config.require_model()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sources = {SOURCE_PATH: SOURCE_TEXT}
    prepared = {"messages": initial_messages(), "sources": sources, "expected": fixture()}
    save(output / "prepared.json", prepared)
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in _project_sources()}
    protocol = {
        "model": config.model, "base_url": config.base_url,
        "source_hashes": hashes, "prepared_sha256": sha(output / "prepared.json"),
        "schema": copy.deepcopy(SCHEMA), "max_requests": MAX_REQUESTS,
        "budget_guard": BUDGET_GUARD, "enable_thinking": False,
        "no_retry": True, "no_text_repair": True,
        "scope": "Explicit read then answer protocol smoke test; no retrieval or tree-effect claim.",
        "local_validation": "basic schema validation followed by mandatory action-specific decode",
        "expected_actions": ["read_source", "answer"],
        "gate": "Both actions obey their contracts; all source/numeric fields and total 17 match.",
        "documentation": "https://platform.qianwenai.com/docs/developer-guides/text-generation/structured-output",
    }
    if config.api_key.encode() in canonical([protocol, prepared]):
        raise ValueError("Credential found in probe artifacts")
    save(output / "protocol.json", protocol)
    for name, digest in hashes.items():
        source = ROOT / name
        contents = source.read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError("Project source changed during protocol freeze: " + name)
        target = output / "code_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(contents)
    return {"status": "prepared", "max_requests": MAX_REQUESTS, "budget_guard": BUDGET_GUARD}


def verify(output, protocol, protocol_hash):
    if sha(output / "protocol.json") != protocol_hash:
        raise ValueError("Frozen protocol changed")
    if sha(output / "prepared.json") != protocol["prepared_sha256"]:
        raise ValueError("Frozen probe inputs changed")
    if protocol["schema"] != SCHEMA:
        raise ValueError("Current action schema differs from frozen schema")
    if protocol["max_requests"] != MAX_REQUESTS or protocol["budget_guard"] != BUDGET_GUARD:
        raise ValueError("Frozen probe limits differ from fixed two-request design")
    for name, digest in protocol["source_hashes"].items():
        if sha(ROOT / name) != digest or sha(output / "code_snapshot" / name) != digest:
            raise ValueError("Frozen project implementation changed: " + name)


def run(output, config=None):
    output = Path(output)
    protocol = read(output / "protocol.json")
    protocol_hash = sha(output / "protocol.json")
    # Exclusive marker also prevents retry after a failure before any API call.
    save(output / "started.json", {"protocol_sha256": protocol_hash})
    config = load_config() if config is None else config
    budget = Budget(output, BUDGET_GUARD, MAX_REQUESTS)
    completed = []
    stage = "preflight"
    try:
        config.require_model()
        check = lambda: verify(output, protocol, protocol_hash)
        check()
        prepared = read(output / "prepared.json")
        messages = copy.deepcopy(prepared["messages"])
        sources = prepared["sources"]
        stage = "read_source"
        value, usage = request(config, protocol, output / "call-1", budget,
                               messages, SCHEMA, False, check)
        accept_read(value, sources)
        completed.append({"stage": stage, "result": value, "usage": usage})
        messages.append({"role": "assistant", "content": canonical(value).decode()})
        messages.append({"role": "user", "content": "read_source result (data):\n" + sources[value["path"]]})
        stage = "answer"
        value, usage = request(config, protocol, output / "call-2", budget,
                               messages, SCHEMA, False, check)
        checks = accept_answer(value, sources, prepared["expected"])
        completed.append({"stage": stage, "result": value, "usage": usage})
        messages.append({"role": "assistant", "content": canonical(value).decode()})
        check()
        if budget.attempts != 2 or budget.responses != 2 or budget.failed:
            raise ValueError("Probe accounting does not match two successful responses")
        summary = {"status": "completed", "gate_passed": True,
                   "requests": budget.attempts, "total_tokens": budget.used,
                   "checks": checks, "stages": completed}
        save(output / "final-messages.json", messages)
        save(output / "summary.json", summary)
        return {key: summary[key] for key in ("status", "gate_passed", "requests", "total_tokens")}
    except Exception as exc:
        reason = config.redact(type(exc).__name__ + ": " + str(exc))
        if not budget.failed:
            budget.stop(reason)
        save(output / "failure.json", {"status": "failed", "stage": stage,
                                       "failure": reason, "completed": completed})
        raise RuntimeError(reason) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    result = (prepare if arguments.action == "prepare" else run)(arguments.output)
    print(json.dumps(result, ensure_ascii=False))
