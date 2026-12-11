"""Meaningful offline integration and error-boundary tests; no model or key reads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import environment_benchmark as benchmark
from experiments.session_revalidation import environment_scenarios as scenarios
from experiments.session_revalidation import resource_resume


class EnvironmentBenchmarkTests(unittest.TestCase):
    def test_registered_matrix_actual_tasks_and_coverage_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'matrix'
            summary = benchmark.run(output)
            self.assertEqual(summary['completed_cases'], 24)
            self.assertEqual(summary['accepted_checks'], 23)
            self.assertEqual(summary['declared_selector_contract_matches'], 23)
            self.assertEqual(summary['business_oracle_matches'], 24)
            self.assertEqual(summary['read_only_checks'], 24)
            self.assertEqual(summary['expected_refusals'], ['sqlite__wal_changed'])
            self.assertEqual(summary['coverage_misses'], [
                'semantic_package__same_version_code_changed', 'undeclared__hidden_input_changed'])
            self.assertEqual(summary['conservative_review_without_output_change'], ['sqlite__selected_schema_changed'])
            self.assertEqual(summary['next_behavior_changed_while_presence_met'], ['future_package__same_version_code_changed'])
            self.assertEqual(summary['model_calls'], 0)
            self.assertIsNone(summary['provider_tokens'])
            self.assertFalse(summary['token_savings_measured'])
            rows = {r['id']: r for r in json.loads((output / 'results.json').read_text())}
            future = rows['future_python__downgraded']
            self.assertEqual(future['predictions']['typed'], [])
            self.assertEqual(future['unmet_requirements'], ['python-ready'])
            self.assertEqual(future['next_step_actual']['expected_error'], 'SyntaxError')
            self.assertEqual(rows['future_package__missing']['next_step_actual']['expected_error'], 'ModuleNotFoundError')
            self.assertEqual(rows['directory__matching_added']['predictions']['frozen_existing_file_hash'], [])
            self.assertEqual(rows['directory__relocated']['changed_resources'], [])
            self.assertEqual(rows['sqlite__unrelated_table_changed']['predictions']['typed'], [])
            self.assertEqual(rows['sqlite__unrelated_table_changed']['predictions']['frozen_existing_file_hash'], ['aggregate', 'report'])
            wal = Path(rows['sqlite__wal_changed']['preserved_check_workspace'])
            self.assertTrue((wal / 'data.sqlite3-wal').is_file())
            self.assertTrue(json.loads((output / 'prepared.json').read_text())['all_prepared_before_mutation'])
            self.assertTrue(json.loads((output / 'completion.json').read_text())['complete'])
            with self.assertRaises(FileExistsError):
                benchmark.run(output)

    def test_failure_is_persisted_and_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'failure'
            with patch.object(resource_resume, 'check', side_effect=RuntimeError('controlled unexpected check failure')) as check:
                with self.assertRaisesRegex(RuntimeError, 'controlled unexpected'):
                    benchmark.run(output, cases=[('directory', 'unchanged'), ('directory', 'matching_added')])
                self.assertEqual(check.call_count, 1)
            failure = json.loads((output / 'failure.json').read_text())
            self.assertEqual(failure['completed_cases'], 0)
            self.assertFalse(failure['retry_permitted'])
            self.assertFalse((output / 'completion.json').exists())
            self.assertEqual(len(json.loads((output / 'prepared.json').read_text())['cases']), 2)
            with self.assertRaises(FileExistsError):
                benchmark.run(output)

    def test_aba_net_state_does_not_claim_transition_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = scenarios.create_fixture(Path(temporary) / 'workspace', 'directory', 'unchanged')
            actual = scenarios.execute(fixture)
            messages = scenarios.messages_for(fixture, actual)
            kwargs = {'python': fixture.python, 'environment': fixture.environment,
                      'package_roots': ['packages'], 'hmac_key': scenarios.HMAC_KEY}
            checkpoint = resource_resume.capture(fixture.workspace, fixture.manifest, messages, **kwargs)
            body = (fixture.workspace / 'data/a.json').read_bytes()
            scenarios.dump(fixture.workspace / 'data/a.json', {'value': 999})
            (fixture.workspace / 'data/a.json').write_bytes(body)
            added = fixture.workspace / 'data/transient.json'
            scenarios.dump(added, {'value': 42})
            added.unlink()
            bundle = resource_resume.check(fixture.workspace, checkpoint, messages, **kwargs)
            self.assertEqual(bundle['changed_resources'], [])
            self.assertEqual(bundle['results_require_review'], [])
            self.assertIn('not a change log', bundle['consistency'])


if __name__ == '__main__':
    unittest.main()
