"""Protocol adversarial tests, independent of the synthetic task matrix."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import resource_resume as resume


class ResourceResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'input.txt').write_text('old')
        self.key = b'unit-test-key-never-use-in-production' * 2
        self.context = dict(python=sys.executable, environment={}, package_roots=[], hmac_key=self.key)
        self.messages = [{'role': 'user', 'content': 'Continue the report.'}]
        self.manifest = {'schema': resume.SCHEMA, 'provenance': 'caller_declared',
            'resources': [{'id': 'data', 'kind': 'file', 'path': 'input.txt'},
                          {'id': 'mode', 'kind': 'env', 'name': 'LAB_MODE'},
                          {'id': 'unselected', 'kind': 'file', 'path': 'unrelated.txt'}],
            'results': [{'id': 'aggregate', 'inputs': ['data'], 'parents': []},
                        {'id': 'report', 'inputs': [], 'parents': ['aggregate']},
                        {'id': 'side', 'inputs': ['unselected'], 'parents': []}],
            'goals': ['report'],
            'requirements': [{'id': 'mode-ready', 'resource': 'mode', 'test': 'present'}]}

    def tearDown(self):
        self.temp.cleanup()

    def capture(self, **kwargs):
        return resume.capture(self.root, self.manifest, self.messages, **self.context, **kwargs)

    def check(self, cp, **context):
        return resume.check(self.root, cp, self.messages, **(self.context | context))

    def test_goal_closure_excludes_unrelated_and_propagates_without_reading_outputs(self):
        cp = self.capture()
        self.assertEqual(cp['scope']['selected_resources'], ['data', 'mode'])
        self.assertEqual(cp['capture_cost']['file_reads'], 2)
        self.assertEqual(cp['capture_cost']['file_bytes'], 6)
        (self.root / 'input.txt').write_text('new')
        bundle = self.check(cp)
        self.assertEqual(bundle['results_require_review'], ['aggregate', 'report'])
        self.assertEqual(bundle['review_causes']['report'], ['data'])
        self.assertEqual(bundle['goal_results_require_review'], ['report'])

    def test_execution_drift_does_not_invalidate_historical_results(self):
        self.context['environment'] = {'LAB_MODE': 'ready'}
        cp = self.capture()
        bundle = self.check(cp, environment={})
        self.assertEqual(bundle['changed_resources'], ['mode'])
        self.assertEqual(bundle['results_require_review'], [])
        self.assertEqual(bundle['unmet_requirements'], ['mode-ready'])
        self.assertEqual(bundle['next_execution_checks'][0]['met'], False)

    def test_same_resource_may_have_both_roles(self):
        self.manifest['results'][0]['inputs'].append('mode')
        cp = self.capture()
        bundle = self.check(cp, environment={'LAB_MODE': ''})
        self.assertEqual(bundle['results_require_review'], ['aggregate', 'report'])
        self.assertTrue(bundle['next_execution_checks'][0]['met'])
        self.assertEqual(bundle['unmet_requirements'], [])

    def test_unmet_requirement_at_pause_remains_explicit_without_drift(self):
        bundle = self.check(self.capture())
        self.assertEqual(bundle['changed_resources'], [])
        self.assertEqual(bundle['unmet_requirements'], ['mode-ready'])
        self.assertFalse(bundle['next_execution_checks'][0]['changed'])

    def test_caller_mutation_cannot_change_frozen_manifest(self):
        cp = self.capture()
        self.manifest['resources'][0]['path'] = 'other.txt'
        self.assertEqual(cp['manifest']['resources'][0]['path'], 'input.txt')

    def test_history_checkpoint_and_wrong_key_rejected_before_probe(self):
        cp = self.capture()
        variants = []
        altered = copy.deepcopy(cp)
        altered['facts']['data']['sha256'] = '0' * 64
        variants.append((altered, self.messages, self.key))
        variants.append((cp, self.messages + [{'role': 'user', 'content': 'changed'}], self.key))
        variants.append((cp, self.messages, b'x' * 32))
        for checkpoint, messages, key in variants:
            with patch.object(resume.adapters, 'snapshot') as probe:
                with self.assertRaises(ValueError):
                    resume.check(self.root, checkpoint, messages,
                                 **(self.context | {'hmac_key': key}))
                probe.assert_not_called()

    def test_graph_unknown_duplicate_cycle_and_unsupported_schema_rejected(self):
        changes = [lambda m: m['results'][0]['parents'].append('report'),
                   lambda m: m['results'][0]['parents'].append('absent'),
                   lambda m: m['results'][0]['inputs'].append('absent'),
                   lambda m: m['results'].append(m['results'][0]),
                   lambda m: m['resources'].append(m['resources'][0]),
                   lambda m: m.update(provenance='execution_observed'),
                   lambda m: m['requirements'][0].update(test='arbitrary_sql')]
        for change in changes:
            manifest = copy.deepcopy(self.manifest)
            change(manifest)
            with self.subTest(change=change), self.assertRaises(ValueError):
                resume.capture(self.root, manifest, self.messages, **self.context)

    def test_budget_is_shared_across_double_snapshot_and_never_truncates(self):
        self.assertEqual(self.capture(limits={'file_bytes': 6})['capture_cost']['file_bytes'], 6)
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.capture(limits={'file_bytes': 5})
        with self.assertRaises(ValueError):
            self.capture(limits={'file_bytes': resume.adapters.HARD_LIMITS['file_bytes'] + 1})

    def test_unstable_pair_rejected_without_retry(self):
        actual = resume.adapters.snapshot
        calls = 0

        def mutate(*args, **kwargs):
            nonlocal calls
            result = actual(*args, **kwargs)
            calls += 1
            if calls == 1:
                (self.root / 'input.txt').write_text('changed')
            return result

        with patch.object(resume.adapters, 'snapshot', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'during validation'):
                self.capture()
        self.assertEqual(calls, 2)

    def test_endpoint_check_does_not_claim_to_detect_aba_or_old_errors(self):
        cp = self.capture()
        (self.root / 'input.txt').write_text('intermediate')
        (self.root / 'input.txt').write_text('old')
        bundle = self.check(cp)
        self.assertEqual(bundle['changed_resources'], [])
        self.assertIn('not a change log', bundle['consistency'])
        self.assertIn('since pause only', bundle['assurance'])

    def test_render_contains_no_fact_values_hashes_or_paths(self):
        secret = 'synthetic-private-value'
        self.context['environment'] = {'LAB_MODE': secret}
        cp = self.capture()
        bundle = self.check(cp)
        rendered = resume.render(bundle)
        for hidden in (secret, 'input.txt', 'hmac_sha256', 'sha256', self.key.decode()):
            self.assertNotIn(hidden, rendered)
        self.assertEqual(bundle['model_calls'], 0)

    def test_python_minimum_is_predicate_not_compatibility_guarantee(self):
        self.manifest['resources'].append({'id': 'runtime', 'kind': 'python'})
        self.manifest['requirements'] = [{'id': 'python-ready', 'resource': 'runtime',
                                          'test': 'python_min', 'minimum': [99, 0, 0]}]
        bundle = self.check(self.capture())
        self.assertEqual(bundle['unmet_requirements'], ['python-ready'])
        self.assertEqual(bundle['results_require_review'], [])


if __name__ == '__main__':
    unittest.main()
