from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.concord_gaia_audit_20261029.concord_adapter import ConcordAdapter, SourceVersion


class ConcordAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.adapter = ConcordAdapter(Path(self.temp.name) / "sources")
        self.a = SourceVersion("Calendar", "version-a", "complete-calendar-events@barrier-1")
        self.b = SourceVersion("Calendar", "version-b", self.a.contract_id)

    def register(self, sequence=0, text="actual native observation", version=None):
        return self.adapter.register_observation(
            sequence, text, versions=[version or self.a], coverage="supported"
        )

    def test_unchanged_preserves_native_prompt_exactly(self):
        self.register()
        messages = [{"role": "user", "content": "request"}, {"role": "tool_response", "content": "actual native observation", "attachments": None}]
        projected = self.adapter.project_messages(messages, {0: 1}, versions=[self.a])
        self.assertEqual(projected.messages, messages)
        self.assertFalse(projected.omitted_sequences)
        self.assertEqual(projected.rows[0]["state"], "valid")

    def test_changed_source_suppresses_observation_not_same_text_in_reasoning(self):
        self.register(text="old value")
        messages = [{"role": "assistant", "content": "old value"}, {"role": "tool_response", "content": "old value"}]
        projected = self.adapter.project_messages(messages, {0: 1}, versions=[self.b])
        self.assertEqual(projected.messages[0], messages[0])
        self.assertNotIn("old value", projected.messages[1]["content"])
        self.assertIn("Some mutable context was omitted", projected.messages[1]["content"])
        self.assertEqual(projected.rows[0]["state"], "stale")
        self.assertIsNone(projected.rows[0]["query_output_changed"])
        self.assertIsNone(projected.rows[0]["incorrect_action_caused"])

    def test_fresh_reread_not_invalidated_by_old_block_coherence(self):
        self.register(text="old result")
        self.register(sequence=1, text="new result", version=self.b)
        messages = [{"role": "tool_response", "content": "old result"}, {"role": "tool_response", "content": "new result"}]
        projected = self.adapter.project_messages(messages, {0: 0, 1: 1}, versions=[self.b])
        self.assertEqual(projected.omitted_sequences, (0,))
        self.assertEqual(projected.messages[-1]["content"], "new result")
        self.assertEqual(projected.rows[1]["state"], "valid")

    def test_no_revival_after_version_returns_to_original(self):
        self.register()
        self.adapter.sync_sources([self.b])
        self.adapter.sync_sources([self.a])
        self.assertEqual(self.adapter.audit_rows()[0]["state"], "stale")

    def test_multiple_sources_and_single_combined_notice(self):
        extra = SourceVersion("Contacts", "one", "contacts-complete@barrier-1")
        self.adapter.register_observation(0, "joined result", versions=[self.a, extra], coverage="supported")
        self.register(1, "calendar only")
        messages = [{"role": "tool_response", "content": "joined result"}, {"role": "tool_response", "content": "calendar only"}]
        projected = self.adapter.project_messages(messages, {0: 0, 1: 1}, versions=[self.b, extra])
        self.assertEqual(projected.omitted_sequences, (0, 1))
        self.assertEqual(len(projected.messages), 1)
        self.assertEqual(projected.messages[0]["content"].count("Some mutable context was omitted"), 1)

    def test_unknown_coverage_explicit_and_never_certified(self):
        self.adapter.register_observation(0, "historical observation", coverage="unknown", reason="No atomic source/result boundary")
        projected = self.adapter.project_messages([{"role": "tool_response", "content": "historical observation"}], {0: 0}, versions=[])
        self.assertEqual(projected.messages[0]["content"], "historical observation")
        self.assertEqual(projected.rows[0]["coverage"], "unknown")
        self.assertIsNone(projected.rows[0]["state"])

    def test_mismatched_native_binding_missing_source_or_changed_contract_raise(self):
        self.register()
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            self.adapter.project_messages([{"content": "different"}], {0: 0}, versions=[self.a])
        with self.assertRaisesRegex(ValueError, "Missing current"):
            self.adapter.project_messages([{"content": "actual native observation"}], {0: 0}, versions=[])
        with self.assertRaisesRegex(ValueError, "contract changed"):
            self.adapter.sync_sources([SourceVersion("Calendar", "version-a", "different")])

    def test_no_implicit_scope_or_unknown_reason(self):
        with self.assertRaisesRegex(ValueError, "explicit source"):
            self.adapter.register_observation(0, "result", coverage="supported")
        with self.assertRaisesRegex(ValueError, "explicit reason"):
            self.adapter.register_observation(0, "result", coverage="unknown")

    def test_projection_rejects_unvalidated_attachments(self):
        self.register()
        with self.assertRaisesRegex(ValueError, "attachments"):
            self.adapter.project_messages([{"content": "actual native observation", "attachments": ["image"]}], {0: 0}, versions=[self.a])


if __name__ == "__main__":
    unittest.main()
