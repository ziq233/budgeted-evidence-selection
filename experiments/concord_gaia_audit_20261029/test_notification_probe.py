"""Offline tests for the existing native HIGH-notification control."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from are.simulation.apps.cab import CabApp
from are.simulation.environment import Environment
from are.simulation.notification_system import VerboseNotificationSystem, VerbosityLevel
from are.simulation.time_manager import TimeManager
from are.simulation.tool_utils import OperationType
from are.simulation.types import Action, CompletedEvent, EventMetadata, EventType

from experiments.concord_gaia_audit_20261029 import notification_probe as probe


class NotificationProbeTest(unittest.TestCase):
    def test_scope_changes_only_notification_factory_and_restores_on_error(self):
        original_env = probe.native_runner_module.Environment
        with self.assertRaisesRegex(ValueError, "offline sentinel"):
            with probe.official_high_notifications():
                notifications = probe.native_runner_module.VerboseNotificationSystem()
                self.assertIs(type(notifications), VerboseNotificationSystem)
                self.assertEqual(notifications.verbosity_level, VerbosityLevel.HIGH)
                self.assertIs(probe.native_runner_module.Environment, original_env)
                raise ValueError("offline sentinel")
        self.assertIs(probe.native_runner_module.VerboseNotificationSystem, VerboseNotificationSystem)

    def test_official_high_notifies_cab_status_with_either_operation_label(self):
        app = CabApp()
        for operation in (OperationType.READ, OperationType.WRITE):
            event = CompletedEvent(
                event_type=EventType.ENV, event_id="offline-notification-probe", event_time=1,
                action=Action(function=CabApp.update_ride_status, app=app,
                              args={"status": "DELAYED"}, operation_type=operation),
                metadata=EventMetadata(return_value="offline probe"),
            )
            medium = VerboseNotificationSystem()
            medium.initialize(TimeManager())
            with probe.official_high_notifications():
                high = probe.native_runner_module.VerboseNotificationSystem()
            high.initialize(TimeManager())
            self.assertIsNone(medium.convert_to_message(event))
            self.assertIsNotNone(high.convert_to_message(event))

    def test_live_entry_reuses_baseline_run_one_only_for_task_three(self):
        output = Path("/tmp/offline-notification-probe")
        def assert_call(actual_output, index):
            self.assertEqual(actual_output, output)
            self.assertEqual(index, 3)
            self.assertEqual(
                probe.native_runner_module.VerboseNotificationSystem().verbosity_level,
                VerbosityLevel.HIGH,
            )
        with patch.object(probe, "verify_probe") as verify, patch.object(
            probe.baseline, "run_one", side_effect=assert_call
        ) as run_one:
            probe.run_probe(output)
            verify.assert_called_once_with(output)
            run_one.assert_called_once_with(output, 3)
        self.assertIs(probe.native_runner_module.VerboseNotificationSystem, VerboseNotificationSystem)

    def test_prepare_freezes_wrapper_and_original_bytes_without_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "baseline"
            base.mkdir()
            wrapper = root / "notification_probe.py"
            wrapper.write_text("offline wrapper fixture\n")
            source = root / "native.py"
            source.write_text("unchanged baseline fixture\n")
            frozen = base / "frozen_source/native.py"
            frozen.parent.mkdir()
            frozen.write_bytes(source.read_bytes())
            parent = {
                "stage": "native_environment_and_opportunity_audit",
                "is_official_concord_baseline": False,
                "tasks": [{"id": f"offline-{i}", "path": f"task-{i}.json", "sha256": str(i)} for i in range(12)],
                "code_sha256": {"native.py": probe.baseline.sha(source)},
                "interpretation": {},
            }
            (base / "protocol.json").write_text(json.dumps(parent))
            out = root / "probe"
            with patch.object(probe.baseline, "ROOT", root), patch.object(
                probe, "WRAPPER_PATH", wrapper
            ), patch.object(probe.baseline, "verify", return_value=(None, parent)), patch.object(
                probe.baseline, "run_one", side_effect=AssertionError("Preparation must not run")
            ):
                protocol = probe.prepare_probe(out, base)
                self.assertEqual(protocol["tasks"], parent["tasks"])
                self.assertEqual(protocol["allowed_task_indices"], [3])
                self.assertEqual((out / "frozen_source/native.py").read_bytes(), source.read_bytes())
                self.assertEqual((out / "frozen_source/notification_probe.py").read_bytes(), wrapper.read_bytes())
                self.assertEqual((out / "baseline_protocol.json").read_bytes(), (base / "protocol.json").read_bytes())
                self.assertIn("Same native prompt construction", protocol["notification_change"]["prompt"])
                with self.assertRaises(FileExistsError):
                    probe.prepare_probe(out, base)


if __name__ == "__main__":
    unittest.main()
