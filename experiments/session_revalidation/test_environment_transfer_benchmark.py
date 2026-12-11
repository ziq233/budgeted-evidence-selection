"""Eight nonnumeric transfer mechanisms and source/input integrity checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import environment_transfer_benchmark as benchmark


class EnvironmentTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temp.name) / 'run'
        cls.summary = benchmark.run(cls.output)
        cls.results = json.loads((cls.output / 'results.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_eight_real_subprocess_results_match_independent_oracles(self):
        self.assertEqual(self.summary['cases'], 8)
        self.assertEqual(self.summary['contract_matches'], 8)
        self.assertEqual(self.summary['business_oracle_matches'], 8)
        self.assertEqual(self.summary['read_only_cases'], 8)
        self.assertEqual(self.summary['business_output_changed_cases'], ['c01', 'c03', 'c05'])
        self.assertEqual(self.summary['model_calls'], 0)
        self.assertIsNone(self.summary['provider_tokens'])
        for record in self.results:
            cell = self.output / record['cell']
            for when in ('before', 'after'):
                actual = json.loads((cell / (when + '_actual.json')).read_text())
                oracle = json.loads((cell / (when + '_oracle.json')).read_text())
                self.assertEqual(actual['result'], oracle)
                self.assertEqual(actual['stderr'], '')
            self.assertEqual(benchmark.tree(cell / 'workspace'), json.loads((cell / 'after_mutation_tree.json').read_text()))

    def test_conservative_reviews_and_future_requirement_are_not_output_changes(self):
        self.assertEqual(self.summary['conservative_review_without_output_change'], ['c04', 'c06'])
        self.assertEqual(self.summary['future_requirement_missing_without_historical_output_change'], ['c08'])
        future = self.results[7]
        self.assertEqual(future['results_require_review'], [])
        self.assertEqual(future['unmet_requirements'], ['next_ready'])
        self.assertEqual(future['actual_changed_results'], [])
        for index in (1, 6):
            self.assertEqual(self.results[index]['results_require_review'], [])
            self.assertEqual(self.results[index]['actual_changed_results'], [])

    def test_all_manifests_histories_and_pause_baselines_frozen_before_mutations(self):
        prepared = json.loads((self.output / 'prepared.json').read_text())
        self.assertTrue(prepared['all_inputs_prepared_before_any_mutation'])
        self.assertEqual(len(prepared['cells']), 8)
        for row in prepared['cells']:
            cell = self.output / row['cell']
            for name, sha256 in row['immutable_sha256'].items():
                self.assertEqual(hashlib.sha256((cell / name).read_bytes()).hexdigest(), sha256)
        # All condition variants of one task expose exactly the same declaration.
        manifests = [json.loads((self.output / ('c' + str(index).zfill(2)) / 'manifest.json').read_text()) for index in range(1, 9)]
        self.assertTrue(all(manifest == manifests[0] for manifest in manifests[:4]))
        self.assertTrue(all(manifest == manifests[4] for manifest in manifests[4:]))
        for manifest in manifests:
            self.assertNotIn('condition', manifest)
            self.assertNotIn('family', manifest)
            self.assertNotIn('expectations', manifest)
        self.assertEqual(json.loads((self.output / 'completion.json').read_text())['code_sha256'], benchmark.code_hashes())

    def test_existing_output_rejected_and_unexpected_source_change_stops(self):
        with self.assertRaises(FileExistsError):
            benchmark.run(self.output)
        other = Path(self.temp.name) / 'source-drift'
        original = benchmark.code_hashes()
        calls = 0
        def changing_hashes():
            nonlocal calls
            calls += 1
            return original if calls == 1 else {**original, 'unexpected': 'drift'}
        with patch.object(benchmark, 'code_hashes', side_effect=changing_hashes):
            with self.assertRaisesRegex(AssertionError, 'frozen source integrity'):
                benchmark.run(other)
        self.assertTrue((other / 'failure.json').exists())
        self.assertFalse((other / 'completion.json').exists())
        self.assertFalse((other / 'results.json').exists())


if __name__ == '__main__':
    unittest.main()
