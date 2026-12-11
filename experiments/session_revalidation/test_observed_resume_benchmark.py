"""Integration checks for registered receipts, timepoints, scope, and failure audit."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import observed_resume
from experiments.session_revalidation import observed_resume_benchmark as benchmark


class ObservedResumeBenchmarkTests(unittest.TestCase):
    def test_registered_matrix_detects_mediated_drift_and_preserves_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'matrix'
            summary = benchmark.run(output)
            self.assertEqual(summary['registered_cases'], 22)
            self.assertEqual(summary['completed_cases'], 22)
            self.assertEqual(summary['accepted_checks'], 21)
            self.assertEqual(summary['receipt_contract_matches'], 21)
            self.assertEqual(summary['business_oracle_matches'], 22)
            self.assertEqual(summary['expected_refusals'], ['sqlite__wal_refused'])
            self.assertEqual(summary['known_coverage_misses'], ['bypass_module__same_version_code_changed'])
            self.assertEqual(summary['conservative_review_without_output_change'], ['source__comment_only'])
            self.assertEqual(summary['read_only_pauses'], 22)
            self.assertEqual(summary['read_only_checks'], 22)
            self.assertEqual(summary['model_calls'], 0)
            self.assertIsNone(summary['provider_tokens'])
            self.assertFalse(summary['token_savings_measured'])
            rows = {row['id']: row for row in json.loads((output / 'results.json').read_text())}
            selected = ['aggregate', 'report']
            self.assertEqual(rows['history__pre_pause_drift']['predictions']['observed_production'], selected)
            self.assertEqual(rows['history__pre_pause_drift']['predictions']['pause_only'], [])
            aba = rows['history__aba_return_to_production']
            self.assertEqual(aba['predictions']['observed_production'], [])
            self.assertEqual(aba['predictions']['pause_only'], selected)
            self.assertEqual(aba['changed_since_production'], [])
            self.assertTrue(aba['changed_since_pause'])
            for identifier in ('sqlite__uncited_row_changed', 'sqlite__unused_column_changed'):
                self.assertEqual(rows[identifier]['predictions']['observed_production'], [])
                self.assertEqual(rows[identifier]['predictions']['whole_table'], selected)
            self.assertEqual(rows['mediated_module__same_version_code_changed']['predictions']['observed_production'], selected)
            bypass = rows['bypass_module__same_version_code_changed']
            self.assertEqual(bypass['predictions']['observed_production'], [])
            self.assertEqual(bypass['actual_selected_results_changed'], selected)
            self.assertEqual(rows['graph__unselected_branch_changed']['actual_all_results_changed'], ['side'])
            self.assertEqual(rows['graph__unselected_branch_changed']['predictions']['observed_production'], [])
            cp = json.loads((output / 'cases/environment__branch_toggled/checkpoint.json').read_text())
            selected_observations = set(cp['scope']['selected_observations'])
            selectors = [item['selector'] for item in cp['observations'] if item['id'] in selected_observations]
            self.assertIn({'kind': 'env', 'name': 'MODE'}, selectors)
            self.assertIn({'kind': 'file', 'path': 'data/left.json'}, selectors)
            self.assertNotIn({'kind': 'file', 'path': 'data/right.json'}, selectors)
            self.assertNotIn({'kind': 'file', 'path': 'data/side.txt'}, selectors)
            wal = Path(rows['sqlite__wal_refused']['preserved_check_workspace'])
            self.assertTrue((wal / 'sources.db-wal').is_file())
            self.assertIsNone(rows['sqlite__wal_refused']['check_cost'])
            production = json.loads((output / 'production_frozen.json').read_text())
            prepared = json.loads((output / 'prepared.json').read_text())
            self.assertTrue(production['all_initial_production_before_any_mutation'])
            self.assertTrue(prepared['all_pauses_before_recovery_mutations'])
            self.assertTrue(prepared['pre_pause_mutations_are_registered_and_not_claimed_postpause'])
            self.assertTrue(json.loads((output / 'completion.json').read_text())['all_prepared_artifacts_preserved'])
            with self.assertRaises(FileExistsError):
                benchmark.run(output)

    def test_unexpected_check_failure_is_persisted_and_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'failure'
            with patch.object(observed_resume, 'check', side_effect=RuntimeError('controlled unexpected detector failure')) as checker:
                with self.assertRaisesRegex(RuntimeError, 'controlled unexpected detector failure'):
                    benchmark.run(output, cases=[('control', 'unchanged'), ('directory', 'matching_added')])
                self.assertEqual(checker.call_count, 1)
            failure = json.loads((output / 'failure.json').read_text())
            self.assertEqual(failure['completed_cases'], 0)
            self.assertEqual(failure['phase'], 'recovery_and_check')
            self.assertFalse(failure['retry_permitted'])
            self.assertFalse(failure['degradation_permitted'])
            self.assertFalse((output / 'completion.json').exists())
            self.assertEqual(len(json.loads((output / 'prepared.json').read_text())['cases']), 2)

    def test_invalid_or_duplicate_case_registration_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            for index, cases in enumerate(([], [('control', 'unchanged')] * 2, [('unknown', 'condition')])):
                output = Path(temporary) / str(index)
                with self.assertRaises(ValueError):
                    benchmark.run(output, cases=cases)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
