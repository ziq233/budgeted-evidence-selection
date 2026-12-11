"""Assertions about isolated native CabApp behavior, not benchmark rescoring."""
import unittest

from experiments.concord_gaia_audit_20261029.cab_observability_repro import minimal_reproduction


class CabObservabilityReproTest(unittest.TestCase):
    def test_update_keeps_message_separate_from_numeric_delay(self):
        result = minimal_reproduction()
        self.assertEqual(result["update_changed_fields"], ["status"])
        self.assertEqual(result["after_update"]["delay"], 8.0)
        self.assertFalse(result["message_is_stored_in_ride_fields"])
        self.assertIn("15 minute", result["update_return"])
        self.assertIsNone(result["notifications"]["MEDIUM"])
        self.assertEqual(result["notifications"]["HIGH"], "CabApp: ride status updated")

    def test_declared_read_mutates_delay_even_with_zero_elapsed_time(self):
        result = minimal_reproduction()
        self.assertEqual(result["read_declared_operation"], "read")
        self.assertEqual(result["update_declared_operation"], "write")
        self.assertEqual(set(result["read_changed_fields"]), {"delay", "delay_history"})
        self.assertTrue(result["read_returns_same_live_ride_object"])
        for control in result["zero_elapsed_positive_delay_controls"]:
            self.assertGreater(control["initial_delay_seconds"], 0)
            self.assertEqual(control["elapsed_seconds"], 0)
            self.assertEqual(control["result_delay_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
