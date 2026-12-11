"""Exploratory single-task control using ARE's existing HIGH notifications.

This module changes one native preset, with its corresponding automatically
generated notification description. All agent, judge, event, asset, clock and
accounting code is reused from the frozen v3 baseline. Preparing never calls a
model; running requires the separate explicit ``run`` command.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time

import are.simulation.scenario_runner as native_runner_module
from are.simulation.notification_system import VerboseNotificationSystem, VerbosityLevel

from experiments.concord_gaia_audit_20261029 import run as baseline
from experiments.concord_gaia_audit_20261029.transport import canonical


BASELINE_OUTPUT = baseline.ROOT / "runs/concord-gaia-native-20261029-v3"
PROBE_OUTPUT = baseline.ROOT / "runs/concord-gaia-notify-probe-20261029-v1"
TASK_INDEX = 3
WRAPPER_PATH = Path(__file__).resolve()
STAGE = "exploratory_native_high_notification_control"
_FACTORY_LOCK = threading.Lock()


@contextmanager
def official_high_notifications():
    """Scoped factory substitution; preserve the native class implementation."""
    if not _FACTORY_LOCK.acquire(blocking=False):
        raise RuntimeError("A notification probe is already active in this process")
    original = native_runner_module.VerboseNotificationSystem
    owner_thread = threading.get_ident()
    try:
        if original is not VerboseNotificationSystem:
            raise RuntimeError("Native notification factory was already replaced")

        def high_factory():
            if threading.get_ident() != owner_thread:
                raise RuntimeError("Concurrent native runs require separate processes")
            return VerboseNotificationSystem(verbosity_level=VerbosityLevel.HIGH)

        native_runner_module.VerboseNotificationSystem = high_factory
        yield
    finally:
        native_runner_module.VerboseNotificationSystem = original
        _FACTORY_LOCK.release()


def prepare_probe(output: Path, baseline_output: Path = BASELINE_OUTPUT) -> dict:
    """Clone verified baseline provenance and freeze this wrapper before any API."""
    output = output.resolve()
    baseline_output = baseline_output.resolve()
    _, parent = baseline.verify(baseline_output)
    if parent["stage"] != "native_environment_and_opportunity_audit":
        raise ValueError("Expected the native v3 baseline protocol")
    if parent.get("is_official_concord_baseline") is not False:
        raise ValueError("This probe must be separate from Concord algorithm scores")
    if len(parent["tasks"]) != 12:
        raise ValueError("The original frozen twelve-task list must be retained")
    parent_path = baseline_output / "protocol.json"
    parent_bytes = parent_path.read_bytes()
    protocol = json.loads(parent_bytes)
    snapshots = {}
    for name, expected in parent["code_sha256"].items():
        frozen = baseline_output / "frozen_source" / name
        if baseline.sha(frozen) != expected:
            raise ValueError("Baseline source snapshot does not match: " + name)
        snapshots[name] = frozen.read_bytes()
    wrapper_name = str(WRAPPER_PATH.relative_to(baseline.ROOT))
    snapshots[wrapper_name] = WRAPPER_PATH.read_bytes()
    protocol["code_sha256"][wrapper_name] = baseline.sha(WRAPPER_PATH)
    protocol.update({
        "stage": STAGE,
        "created_time_ns": time.time_ns(),
        "purpose": "Post-observation causal diagnostic of task 03's missing cab-status notification using the existing native HIGH preset; not a proposed method or confirmatory accuracy/token comparison.",
        "is_official_concord_baseline": False,
        "is_exploratory_control": True,
        "allowed_task_indices": [TASK_INDEX],
        "baseline_protocol_path": str(parent_path),
        "baseline_protocol_sha256": baseline.sha(parent_path),
        "notification_change": {
            "from": "VerboseNotificationSystem() / MEDIUM",
            "to": "VerboseNotificationSystem(verbosity_level=VerbosityLevel.HIGH)",
            "scope": "Official complete preset, not a task-specific notification whitelist",
            "prompt": "Same native prompt construction; only the notification description changes naturally with the official HIGH preset. No manually edited instructions, answer hints, or task-specific prompt.",
            "unchanged": "Original task bytes, oracle, judge, native event graph/timing, measured clock, limits, agent loop, provider settings, filesystem guard, and full cost ledger",
        },
    })
    protocol["interpretation"]["no_selection_after_results"] = (
        "This is an explicitly exploratory probe of the already observed task at index 03. "
        "The original twelve-task manifest remains intact; only index 03 may run here. "
        "It is not an independent holdout or a claim of improved correctness or token efficiency."
    )
    protocol["interpretation"]["not_a_new_method"] = (
        "HIGH is an existing official configuration. A success would identify a simple existing control, not a Concord innovation."
    )
    if output.exists():
        raise FileExistsError("Refusing to replace an existing probe output directory")
    output.mkdir(parents=True)
    for name, data in snapshots.items():
        target = output / "frozen_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)
        if baseline.sha(target) != protocol["code_sha256"][name]:
            raise ValueError("Source changed while freezing probe: " + name)
    with (output / "baseline_protocol.json").open("xb") as handle:
        handle.write(parent_bytes)
    with (output / "protocol.json").open("xb") as handle:
        handle.write(canonical(protocol) + b"\n")
    return protocol


def verify_probe(output: Path) -> dict:
    _, protocol = baseline.verify(output)
    if protocol.get("stage") != STAGE or protocol.get("allowed_task_indices") != [TASK_INDEX]:
        raise ValueError("Probe protocol does not authorize exactly original task 03")
    if protocol.get("is_exploratory_control") is not True:
        raise ValueError("Notification probe must be labeled exploratory")
    if protocol.get("is_official_concord_baseline") is not False:
        raise ValueError("Notification probe cannot be counted as a Concord score")
    if baseline.sha(Path(protocol["baseline_protocol_path"])) != protocol["baseline_protocol_sha256"]:
        raise ValueError("Parent baseline protocol changed")
    if baseline.sha(output / "baseline_protocol.json") != protocol["baseline_protocol_sha256"]:
        raise ValueError("Saved parent protocol changed")
    parent = json.loads((output / "baseline_protocol.json").read_bytes())
    if protocol["tasks"] != parent["tasks"]:
        raise ValueError("Original task manifest changed")
    expected_code = {**parent["code_sha256"], str(WRAPPER_PATH.relative_to(baseline.ROOT)): baseline.sha(WRAPPER_PATH)}
    if protocol["code_sha256"] != expected_code:
        raise ValueError("Probe source set differs from baseline plus the frozen wrapper")
    for name, expected in protocol["code_sha256"].items():
        if baseline.sha(output / "frozen_source" / name) != expected:
            raise ValueError("Probe source snapshot changed: " + name)
    return protocol


def run_probe(output: Path) -> None:
    """The only live entry point; root dispatches this after preparation review."""
    verify_probe(output)
    with official_high_notifications():
        baseline.run_one(output, TASK_INDEX)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=PROBE_OUTPUT)
    parser.add_argument("--baseline-output", type=Path, default=BASELINE_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        protocol = prepare_probe(output, args.baseline_output)
        print(json.dumps({
            "prepared": str(output), "stage": protocol["stage"],
            "allowed_task_indices": protocol["allowed_task_indices"],
            "task_id": protocol["tasks"][TASK_INDEX]["id"],
            "api_calls": 0,
        }))
    else:
        run_probe(output)


if __name__ == "__main__":
    main()
