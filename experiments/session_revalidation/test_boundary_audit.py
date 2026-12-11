import json
from pathlib import Path
import tempfile
import unittest

from experiments.session_revalidation.boundary_audit import audit, load, run


class BoundaryAuditTests(unittest.TestCase):
    def test_pre_pause_recomputation_and_post_pause_drift_are_distinguished(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            result = run(root)
            self.assertEqual(result, audit(root))
            self.assertEqual(result['model_calls'], 0)
            unchanged = result['unchanged_after_pause']
            self.assertTrue(unchanged['pause_to_resume_hash_equal'])
            self.assertEqual(unchanged['actual_changed_paths_after_pause'], [])
            self.assertEqual(unchanged['all_changed_paths_relative_to_old_observations'], ['parameter.json', 'result.json'])
            self.assertEqual(unchanged['latest_closure_changed_paths'], [])
            changed = result['changed_after_pause']
            self.assertEqual(changed['latest_closure_changed_paths'], ['parameter.json'])
            self.assertEqual(changed['latest_tail_changed_paths'], [])

    def test_audit_rejects_changed_workspace_and_false_pause_equality_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            run(root)
            path = root / 'unchanged_after_pause' / 'workspace' / 'parameter.json'
            original = path.read_text()
            path.write_text(json.dumps({'scale': 99}))
            with self.assertRaises(AssertionError):
                audit(root)
            path.write_text(original)
            rows = load(root / 'results.json')
            rows[0]['pause_to_resume_hash_equal'] = False
            encoded = json.dumps(rows, indent=2)
            (root / 'results.json').write_text(encoded)
            (root / 'unchanged_after_pause' / 'evidence.json').write_text(json.dumps(rows[0], indent=2))
            with self.assertRaises(AssertionError):
                audit(root)


if __name__ == '__main__':
    unittest.main()
