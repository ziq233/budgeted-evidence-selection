"""Offline evidence for the native cab notification/read observability mismatch.

Uses only already completed calls and actual agent inputs from the HIGH probe,
plus fresh synthetic CabApp instances. Does not read oracle/future events, call
a model, modify the benchmark, or infer a numeric world fact from message text.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import random
import subprocess

from are.simulation.apps.cab import CabApp, Ride
from are.simulation.notification_system import VerboseNotificationSystem, VerbosityLevel
from are.simulation.tool_utils import OperationType
from are.simulation.types import Action, CompletedEvent, EventMetadata, EventType, disable_events


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "reproductions/are-20261026/upstream"
PROBE = ROOT / "runs/concord-gaia-notify-probe-20261029-v1/03-0880_1aeo5r6r2dfv8ix1viup0311nznv3ke8"
OUTPUT = ROOT / "runs/concord-gaia-cab-observability-20261029-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


class FixedOfflineClock:
    def __init__(self, value: float):
        self.value = value

    def time(self) -> float:
        return self.value


def source_reference(function) -> dict:
    original = inspect.unwrap(function)
    source_file = Path(inspect.getsourcefile(original)).resolve()
    _, line = inspect.getsourcelines(original)
    return {"path": str(source_file.relative_to(ROOT)), "line": line,
            "sha256": sha(source_file), "source": inspect.getsource(original)}


def minimal_reproduction() -> dict:
    """Fresh isolated objects; fixtures are explicitly not benchmark outcomes."""
    fixture_time = 1_700_000_000.0
    fixture_message = "Synthetic driver message claims a 15 minute delay."
    app = CabApp(name="OfflineFixtureCabs")
    app.rng = random.Random(0)
    app.register_time_manager(FixedOfflineClock(fixture_time))
    ride = Ride(ride_id="offline-fixture", status="BOOKED", price=10.0,
                time_stamp=fixture_time, delay=8.0, delay_history=[])
    app.on_going_ride = ride
    app.ride_history = [ride]
    before_update = asdict(ride)
    with disable_events():
        update_return = app.update_ride_status("DELAYED", fixture_message)
    after_update = asdict(ride)
    event = CompletedEvent(
        event_type=EventType.ENV, event_id="offline-fixture-event", event_time=fixture_time,
        action=Action(app=app, function=CabApp.update_ride_status,
                      args={"status": "DELAYED", "message": fixture_message},
                      operation_type=OperationType.READ),
        metadata=EventMetadata(return_value=update_return),
    )
    notification_results = {}
    for level in (VerbosityLevel.MEDIUM, VerbosityLevel.HIGH):
        notifications = VerboseNotificationSystem(level)
        notifications.initialize(FixedOfflineClock(fixture_time))
        message = notifications.convert_to_message(event)
        notification_results[level.name] = message.message if message is not None else None
    with disable_events():
        read_return = app.get_current_ride_status()
    after_read = asdict(ride)
    zero_elapsed_controls = []
    for delay in (8.0, 900.0, 1800.0):
        control = Ride(ride_id="offline-positive-delay-control", delay=delay, time_stamp=fixture_time)
        control.update_delay(fixture_time, random.Random(0))
        zero_elapsed_controls.append({
            "initial_delay_seconds": delay, "elapsed_seconds": 0.0,
            "result_delay_seconds": control.delay,
        })
    return {
        "fixture_only": True,
        "fixture_message_claim_is_not_numeric_ground_truth": True,
        "before_update": before_update,
        "update_return": update_return,
        "after_update": after_update,
        "update_changed_fields": [key for key in before_update if before_update[key] != after_update[key]],
        "message_is_stored_in_ride_fields": fixture_message in json.dumps(after_update),
        "notifications": notification_results,
        "after_read": after_read,
        "read_changed_fields": [key for key in after_update if after_update[key] != after_read[key]],
        "read_returns_same_live_ride_object": read_return is ride,
        "read_declared_operation": CabApp.get_current_ride_status.__operation_type__.value,
        "update_declared_operation": CabApp.update_ride_status.__operation_type__.value,
        "zero_elapsed_positive_delay_controls": zero_elapsed_controls,
    }


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content if part.get("type") == "text")
    raise TypeError("Unexpected wire message content type")


def actual_visible_evidence(probe: Path) -> dict:
    completed = jsonl(probe / "completed_calls.jsonl")
    logs = jsonl(probe / "agent_logs.jsonl")
    agent_requests = [row for row in jsonl(probe / "requests.jsonl") if row["role"] == "agent"]
    updates = [row for row in completed if row["initiator"] == "ENV"
               and row["app_class"] == "CabApp" and row["function"] == "update_ride_status"]
    reads = [row for row in completed if row["initiator"] == "AGENT"
             and row["app_class"] == "CabApp" and row["function"] == "get_current_ride_status"]
    orders = [row for row in completed if row["initiator"] == "AGENT"
              and row["app_class"] == "CabApp" and row["function"] == "order_ride"]
    if len(updates) != 1 or len(reads) != 1 or len(orders) != 1:
        raise ValueError("Expected exactly the audited probe's one booking, update, and status read")
    update, read, order = updates[0], reads[0], orders[0]
    driver_message = update["arguments"]["message"]
    notifications = [row for row in logs if row["log"]["log_type"] == "environment_notifications"
                     and "CabApp: ride status updated" in row["log"].get("content", "")]
    observations = [row for row in logs if row["log"]["log_type"] == "observation"
                    and "Status: DELAYED" in row["log"].get("content", "")]
    request_checks = []
    for row in agent_requests:
        text = "\n".join(message_text(message) for message in row["payload"]["messages"])
        request_checks.append({
            "request_number": row["request_number"],
            "contains_exact_driver_message": driver_message in text,
            "contains_15_minutes_phrase": "15 minutes" in text,
            "contains_generic_status_notification": "CabApp: ride status updated" in text,
            "contains_zero_delay_observation": "Delay: 0.0 mins" in text,
        })
    usage = json.loads((probe / "usage.json").read_text())
    result = json.loads((probe / "result.json").read_text())
    if sha(probe / "agent_logs.jsonl") != result["agent_logs_sha256"]:
        raise ValueError("Actual agent log hash no longer matches its result")
    return {
        "task_id": result["task_id"],
        "native_success_unchanged": result["native_result"]["success"],
        "workflow_total_tokens_unchanged": usage["total_tokens"],
        "api_calls_by_role": {role: values["requests"] for role, values in usage["roles"].items()},
        "original_booking": {"sequence": order["sequence"], "ride": order["return_value"]["fields"]},
        "actual_env_update": {"sequence": update["sequence"], "arguments": update["arguments"],
                              "return_value": update["return_value"], "recorded_operation_type": update["operation_type"]},
        "actual_status_read": {"sequence": read["sequence"], "return_value": read["return_value"]["fields"],
                               "recorded_operation_type": read["operation_type"]},
        "actual_native_notification_logs": notifications,
        "actual_native_status_observation_logs": observations,
        "agent_request_visibility_checks": request_checks,
        "visibility_scope": "Exact text checks in actual agent-role wire messages; online judge inputs are excluded.",
        "numeric_delay_ground_truth_from_driver_message": "UNKNOWN: message claims 15 minutes; no independent numeric-world truth is inferred from prose.",
        "input_file_sha256": {name: sha(probe / name) for name in (
            "completed_calls.jsonl", "agent_logs.jsonl", "requests.jsonl", "usage.json", "result.json"
        )},
    }


def build_evidence(probe: Path = PROBE) -> dict:
    return {
        "kind": "offline_native_cab_observability_reproduction",
        "model_api_calls": 0,
        "upstream_commit": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "reproduction": minimal_reproduction(),
        "actual_high_probe": actual_visible_evidence(probe),
        "source_references": {
            "update_delay": source_reference(Ride.update_delay),
            "update_ride_status": source_reference(CabApp.update_ride_status),
            "get_current_ride_status": source_reference(CabApp.get_current_ride_status),
        },
        "limits": [
            "No benchmark, official grading, original run, or upstream code is modified.",
            "The live probe is exploratory and unsuccessful; its entire 90051-token cost remains counted.",
            "The fixture proves concrete native state transitions, not real-world driver truth or an alternative task score.",
            "This is an observability/read-side-effect issue; it does not establish stale-context causation or a new research contribution.",
            "No oracle actions, future event queues, labels, or reference answers are used by this reproduction.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--probe", type=Path, default=PROBE)
    args = parser.parse_args()
    evidence = build_evidence(args.probe.resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "evidence.json").open("x", encoding="utf-8") as handle:
        json.dump(evidence, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    (output / "cab_observability_repro.py").write_bytes(Path(__file__).read_bytes())
    print(json.dumps({"output": str(output), "model_api_calls": 0,
                      "read_changed_fields": evidence["reproduction"]["read_changed_fields"],
                      "original_probe_tokens": evidence["actual_high_probe"]["workflow_total_tokens_unchanged"]}))


if __name__ == "__main__":
    main()
