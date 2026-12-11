"""Small synthetic audit fixtures, never benchmark results."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.concord_gaia_audit_20261029.trace_audit import (
    audit_completed_calls,
    audit_event_identity,
    audit_ledger,
    audit_world_logs,
    canonical,
    digest,
)


class TraceAuditTest(unittest.TestCase):
    def test_native_logged_event_rename_is_verified_without_oracle_contents(self):
        calls = [{"event_id": "actual-id", "sequence": 1, "initiator": "AGENT", "event_time_native": 1.5,
                  "app_name": "Cabs", "function": "order_ride", "arguments": {"where": "here"}}]
        exported = [{"event_id": "OracleEvent-matched-id", "event_type": "AGENT", "event_time": 1.5,
                     "action": {"app": "Cabs", "function": "order_ride",
                                "args": [{"name": "where", "value": "here", "value_type": "str"}]}}]
        runtime_log = "are.simulation.scenarios.utils.turn_conditions: Replacing event id actual-id with id OracleEvent-matched-id for future placeholder resolution."
        report = audit_event_identity(exported, calls, runtime_log)
        self.assertEqual(report["sidecar_ids_missing_from_export"], [])
        self.assertEqual(report["raw_sidecar_ids_missing_from_export"], ["actual-id"])
        self.assertTrue(report["native_renames_verified"][0]["primitive_arguments_equal"])
        self.assertEqual(audit_event_identity(exported, calls, "")["sidecar_ids_missing_from_export"], ["actual-id"])

    def test_imported_read_label_does_not_erase_declared_background_write(self):
        rows = [{"sequence": 1, "event_id": "e1", "initiator": "ENV", "operation_type": "read",
                 "exception": None, "app_class": "EmailClientV2", "app_name": "Emails",
                 "function": "create_and_add_email", "arguments": {}, "return_value": "new-id"}]
        report = audit_completed_calls(rows)
        self.assertEqual(report["background_successful_write_calls"], 0)
        self.assertEqual(report["background_successful_declared_write_sequences"], [1])
        self.assertEqual(len(report["event_vs_method_operation_conflicts"]), 1)

    def test_changed_repeated_return_does_not_claim_staleness_or_causality(self):
        def call(sequence, initiator, operation, value):
            return {"sequence": sequence, "event_id": f"e{sequence}",
                    "initiator": initiator, "operation_type": operation,
                    "exception": None, "app_class": "Calendar", "app_name": "calendar",
                    "function": "read" if operation == "read" else "write",
                    "arguments": {"id": "one"}, "return_value": value}
        report = audit_completed_calls([
            call(1, "AGENT", "read", []),
            call(2, "ENV", "write", None),
            call(3, "AGENT", "read", ["new"]),
        ])
        self.assertEqual(report["background_successful_write_calls"], 1)
        self.assertEqual(report["changed_raw_return_pairs"], 1)
        pair = report["repeated_identical_agent_read_pairs"][0]
        self.assertEqual(pair["intervening_background_write_callback_sequences"], [2])
        self.assertIsNone(pair["causal_source_change_confirmed"])

    def test_exact_native_inputs_and_coexposure_but_no_gold_leak_claim(self):
        old = "[OUTPUT OF STEP 1] Observation:\n***\nold\n***\n"
        new = "[OUTPUT OF STEP 2] Observation:\n***\nnew\n***\n"
        native = [{"role": "tool-response", "content": old, "attachments": None},
                  {"role": "tool-response", "content": new, "attachments": None}]
        logs = [
            {"log_type": "tool_call", "tool_name": "Calendar__read", "tool_arguments": {"id": "one"}},
            {"log_type": "observation", "id": "o1", "content": "old"},
            {"log_type": "tool_call", "tool_name": "Calendar__read", "tool_arguments": {"id": "one"}},
            {"log_type": "observation", "id": "o2", "content": "new"},
            {"log_type": "llm_input", "content": native},
        ]
        requests = [{"request_number": 4, "role": "agent", "payload": {
            "messages": [{"role": "user", "content": old}, {"role": "user", "content": new}]}}]
        report = audit_world_logs([json.dumps(item) for item in logs], requests)
        self.assertEqual(report["agent_request_input_not_matched_to_native_logs"], [])
        pair = report["repeated_identical_tool_call_observations"][0]
        self.assertTrue(pair["observation_text_changed"])
        self.assertEqual(pair["coexposed_agent_request_numbers"], [4])
        self.assertIsNone(report["stale_exposure_confirmed"])
        self.assertIsNone(report["incorrect_action_from_stale_observation_confirmed"])

    def test_added_agent_hint_breaks_exact_native_input_check(self):
        logs = [{"log_type": "llm_input", "content": [{"role": "user", "content": "original"}]}]
        requests = [{"request_number": 1, "role": "agent", "payload": {
            "messages": [{"role": "user", "content": "original plus hidden hint"}]}}]
        self.assertEqual(audit_world_logs(logs, requests)["agent_request_input_not_matched_to_native_logs"], [1])

    def test_missing_native_logs_are_unknown_not_evidence_of_prompt_mutation(self):
        requests = [{"request_number": 1, "role": "agent", "payload": {
            "messages": [{"role": "user", "content": "original"}]}}]
        report = audit_world_logs([], requests)
        self.assertEqual(report["agent_request_input_not_matched_to_native_logs"], [])
        self.assertEqual(report["agent_requests_unverified_missing_native_logs"], [1])

    def test_image_attachment_has_exact_independent_wire_conversion(self):
        logs = [{"log_type": "llm_input", "content": [{"role": "tool-response", "content": "image",
                 "attachments": [{"mime": "image/png", "base64_data": "aGVsbG8=", "name": "fixture"}]}]}]
        requests = [{"request_number": 1, "role": "agent", "payload": {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "image"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
        ]}]}}]
        report = audit_world_logs(logs, requests)
        self.assertEqual(report["multimodal_request_input_provenance_unverified"], [])
        self.assertEqual(report["agent_requests_unverified_missing_native_logs"], [])

    def ledger_fixture(self, directory, *, add_missing_request=False):
        payload = {"messages": [{"role": "user", "content": "task"}]}
        request = {"request_number": 1, "role": "online_judge", "payload": payload,
                   "payload_sha256": digest(payload)}
        raw = json.dumps({"usage": {"prompt_tokens": 8, "completion_tokens": 1,
                                     "total_tokens": 9, "prompt_tokens_details": {"cached_tokens": 3}},
                          "choices": [{"finish_reason": "length"}]})
        response = {"request_number": 1, "role": "online_judge", "raw_response": raw,
                    "redacted": False, "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                    "elapsed_seconds": 0.5}
        usage = {"attempts": 2 if add_missing_request else 1, "responses": 1, "accounted_responses": 1,
                 "roles": {"online_judge": {"requests": 1, "prompt_tokens": 8, "completion_tokens": 1,
                                            "total_tokens": 9, "cached_tokens": 3, "api_seconds": 0.5}},
                 "total_tokens": 9, "accounting_complete": not add_missing_request,
                 "failure": "Completion length failure"}
        requests = [request]
        if add_missing_request:
            requests.append({**request, "request_number": 2})
        (directory / "requests.jsonl").write_bytes(b"".join(canonical(item) + b"\n" for item in requests))
        (directory / "responses.jsonl").write_bytes(canonical(response) + b"\n")
        (directory / "usage.json").write_bytes(canonical(usage))

    def test_paid_failed_judge_completion_is_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.ledger_fixture(directory)
            report = audit_ledger(directory)
            self.assertEqual(report["workflow_total_tokens"], 9)
            self.assertTrue(report["accounting_complete"])
            self.assertIsNotNone(report["latched_failure"])

    def test_missing_response_keeps_cost_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.ledger_fixture(directory, add_missing_request=True)
            report = audit_ledger(directory)
            self.assertEqual(report["workflow_total_tokens"], 9)
            self.assertFalse(report["accounting_complete"])
            self.assertEqual(report["missing_response_request_numbers"], [2])


if __name__ == "__main__":
    unittest.main()
