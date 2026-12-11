import copy
import json
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.claim_resume import core, screen


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def case(self, condition='unchanged'):
        return screen.prepare(self.root / condition, condition)

    def resume(self, f, **kwargs):
        return core.resume(f['workspace'], f['contract'], f['history'], f['checkpoint'],
                           f['goals'], key=screen.KEY, **kwargs)

    def test_changed_numeric_value_does_not_invalidate_threshold_claim(self):
        f = self.case('scores_change_claim_holds')
        result = self.resume(f)
        self.assertEqual(result['changed_outputs'], [])
        self.assertIn('quality_pass', result['unchanged_despite_source_change'])
        self.assertEqual(result['values'], screen.oracle(f['workspace'], f['goals']))

    def test_exact_number_is_not_reused_from_a_weaker_predicate(self):
        result = self.resume(self.case('exact_mean_changes'))
        self.assertEqual(result['changed_outputs'], ['mean_score'])
        self.assertEqual(len(result['facts']), 1)
        self.assertEqual(result['cost']['observe_calls'], 2)

    def test_negative_dependencies_include_new_matches(self):
        for condition, goal in [('new_matching_file', 'no_pending_files'),
                                ('new_matching_sql_row', 'no_pending_jobs')]:
            with self.subTest(condition=condition):
                result = self.resume(self.case(condition))
                self.assertEqual(result['changed_outputs'], [goal])
                self.assertFalse(result['values'][goal])

    def test_unmatched_additions_do_not_change_observation(self):
        for condition in ['new_unmatched_file', 'new_unmatched_sql_row']:
            with self.subTest(condition=condition):
                result = self.resume(self.case(condition))
                self.assertEqual(result['changed_sources'], [])

    def test_changed_claim_contract_rejected_before_io(self):
        f = self.case('contract_changed')
        with patch.object(core._Budget, 'observe', side_effect=AssertionError('must not read')):
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                self.resume(f)

    def test_tampered_checkpoint_and_history_are_rejected(self):
        f = self.case()
        for kind in ['value', 'history']:
            bad = copy.deepcopy(f)
            if kind == 'value':
                bad['checkpoint']['body']['values']['quality_pass'] = False
            else:
                bad['history'][1]['content'] += ' edited'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.resume(bad)

    def test_out_of_scope_output_is_not_certified(self):
        f = self.case()
        f['goals'] = ['raw']
        with self.assertRaisesRegex(ValueError, 'outside the declared contract'):
            self.resume(f)

    def test_budget_failure_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'budget exceeded'):
            self.resume(self.case(), limits={'files': 1})

    def test_field_disappears_no_default_or_partial_success(self):
        with self.assertRaises(KeyError):
            self.resume(self.case('missing_required_field'))

    def test_unsupported_code_and_future_dependencies_rejected(self):
        for node in [{'op': 'python', 'code': 'print(1)'},
                     {'op': 'count', 'args': ['later']}]:
            with self.subTest(node=node), self.assertRaises(ValueError):
                core.evaluate(self.root, {'schema': core.SCHEMA, 'nodes': {'x': node},
                                         'outputs': ['x']}, ['x'], key=screen.KEY)

    def test_checkpoint_and_contract_roundtrip_and_cycle_detection(self):
        f = self.case()
        self.assertEqual(self.resume(f)['values'], self.resume(json.loads(core.canonical(f)))['values'])
        cyclic = {'schema': core.SCHEMA, 'nodes': {'a': {'op': 'count', 'args': ['b']},
                  'b': {'op': 'count', 'args': ['a']}}, 'outputs': ['a']}
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            core.validate(cyclic, ['a'])

    def test_numeric_and_structural_equality_do_not_alias(self):
        self.assertTrue(core._equal(Fraction(1, 2), 0.5))
        self.assertFalse(core._equal(Fraction(1, 2), {'rational': [1, 2]}))
        self.assertFalse(core._equal(True, 1))

    def test_duplicate_json_keys_nonfinite_and_boolean_numbers_rejected(self):
        for i, body in enumerate(['[{"score":80,"score":90}]', '[{"score":NaN}]', '[{"score":true}]']):
            f = screen.prepare(self.root / str(i), 'unchanged')
            (Path(f['workspace']) / 'measurements.json').write_text(body)
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.resume(f)

    def test_shared_selectors_only_read_once_per_pass(self):
        f = self.case()
        result = self.resume(f)
        self.assertEqual(result['cost']['observe_calls'], 6)
        self.assertEqual(result['dependencies']['quality_pass'], result['dependencies']['sample_pass'])

    def test_change_between_passes_detected(self):
        f = self.case()
        original = core._Budget.observe
        count = 0

        def changing(budget, *args, **kwargs):
            nonlocal count
            result = original(budget, *args, **kwargs)
            count += 1
            if count == 3:
                (Path(f['workspace']) / 'pending' / 'race.csv').write_text('score\n85\n')
            return result

        with patch.object(core._Budget, 'observe', changing):
            with self.assertRaisesRegex(ValueError, 'changed during'):
                self.resume(f)

    def test_full_offline_screen_and_strong_baseline(self):
        result = screen.run(self.root / 'screen')
        self.assertEqual(result['successful_cases'], 9)
        self.assertEqual(result['expected_errors'], 3)
        for row in result['cases']:
            if row['status'] == 'correct':
                self.assertEqual(row['goal_batch_payload_bytes'], row['claim_values_payload_bytes'])
                self.assertGreater(row['certificate_payload_bytes'], row['goal_batch_payload_bytes'])


if __name__ == '__main__':
    unittest.main()
