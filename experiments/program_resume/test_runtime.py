import copy
from fractions import Fraction
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from experiments.program_resume import runtime, screen


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'workspace'
        self.history = screen.setup(self.root, 'research', 'unchanged')

    def capture(self, source=None):
        if source is not None:
            (self.root / 'analysis.py').write_text(source)
        return runtime.capture(self.root, 'analysis.py', self.history, key=screen.KEY)

    def resume(self, checkpoint, goals, **kwargs):
        return runtime.resume(self.root, self.history, checkpoint, goals, key=screen.KEY, **kwargs)

    def paths(self, result):
        return {entry['selector']['path'] for entry in result['facts'].values()}

    def test_source_compiles_without_handwritten_nodes_or_edges(self):
        checkpoint, result = self.capture()
        self.assertEqual(result['model_calls'], 0)
        self.assertEqual(result['values'], screen.oracle(self.root, 'research', result['declared_outputs']))
        self.assertIn('primary.json', self.paths(result))
        self.assertNotIn('secondary.json', self.paths(result))
        quality = {result['facts'][i]['selector']['path'] for i in result['dependencies']['quality_pass']}
        self.assertEqual(quality, {'analysis.py', 'config.json', 'primary.json'})
        self.assertEqual(checkpoint['body']['plan_sha256'], runtime.digest(runtime.compile_program(screen.RESEARCH)))

    def test_branch_switch_discovers_new_dependency_and_drops_old(self):
        checkpoint, _ = self.capture()
        screen.mutate(self.root, 'branch_switch')
        result = self.resume(checkpoint, ['quality_pass'])
        self.assertFalse(result['values']['quality_pass'])
        self.assertEqual(screen.selectors(result, 'added_dependencies'), [{'kind': 'file', 'path': 'secondary.json'}])
        removed = [checkpoint['body']['facts'][i]['selector']['path'] for i in result['removed_dependencies']]
        self.assertEqual(removed, ['primary.json'])
        self.assertNotIn('primary.json', self.paths(result))

    def test_selected_goal_skips_unrelated_broken_database(self):
        checkpoint, _ = self.capture()
        screen.mutate(self.root, 'goal_slice')
        result = self.resume(checkpoint, ['quality_pass'])
        self.assertEqual(self.paths(result), {'analysis.py', 'config.json', 'primary.json'})
        self.assertEqual(result['cost']['observe_calls'], 6)
        self.assertTrue(result['values']['quality_pass'])
        with self.assertRaises(sqlite3.DatabaseError):
            self.resume(checkpoint, ['no_pending_jobs'])

    def test_changed_value_and_changed_predicate_are_distinguished(self):
        checkpoint, _ = self.capture()
        screen.mutate(self.root, 'scores_hold')
        result = self.resume(checkpoint, ['quality_pass', 'mean_score'])
        self.assertEqual(result['changed_outputs'], ['mean_score'])
        self.assertEqual(result['unchanged_despite_source_change'], ['quality_pass'])

    def test_new_file_enumeration_records_new_file_content(self):
        checkpoint, _ = self.capture(screen.BATCHES)
        screen.mutate(self.root, 'new_matching_member')
        result = self.resume(checkpoint, ['total'])
        self.assertEqual(result['values'], {'total': 110})
        self.assertIn('batches/two.json', self.paths(result))
        self.assertEqual(screen.selectors(result, 'added_dependencies'), [{'kind': 'file', 'path': 'batches/two.json'}])
        screen.save(self.root / 'batches' / 'two.json', {'score': 50})
        self.assertEqual(self.resume(checkpoint, ['total'])['values'], {'total': 120})

    def test_dynamic_sql_predicate_is_a_new_selector(self):
        checkpoint, _ = self.capture(screen.JOBS)
        screen.mutate(self.root, 'predicate_switch')
        result = self.resume(checkpoint, ['count'])
        self.assertEqual(result['values'], {'count': 1})
        self.assertEqual(len(result['added_dependencies']), 1)
        self.assertEqual(screen.selectors(result, 'added_dependencies')[0]['where_eq'], {'status': 'done'})

    def test_unmatched_new_file_and_row_do_not_change_observations(self):
        for source, condition, goals in [(screen.BATCHES, 'new_unmatched_member', ['total']),
                                         (screen.JOBS, 'new_unmatched_row', ['none'])]:
            checkpoint, _ = self.capture(source)
            screen.mutate(self.root, condition)
            result = self.resume(checkpoint, goals)
            self.assertEqual(result['changed_sources'], [])
            self.assertEqual(result['changed_outputs'], [])

    def test_boolean_short_circuit_rechecks_guard_then_finds_new_read(self):
        source = '''def produce(ctx):
    config = ctx.read_json("config.json")
    return {"ok": config["mode"] == "primary" or ctx.read_json("secondary.json")[0]["score"] >= 80}
'''
        checkpoint, captured = self.capture(source)
        self.assertNotIn('secondary.json', self.paths(captured))
        screen.mutate(self.root, 'branch_switch')
        resumed = self.resume(checkpoint, ['ok'])
        self.assertFalse(resumed['values']['ok'])
        self.assertIn('secondary.json', self.paths(resumed))

    def test_failed_comprehension_filter_is_a_dependency(self):
        source = '''def produce(ctx):
    rows = ctx.read_json("primary.json")
    selected = [row["score"] for row in rows if row["score"] > 90]
    return {"count": len(selected)}
'''
        checkpoint, captured = self.capture(source)
        self.assertEqual(captured['values'], {'count': 0})
        screen.save(self.root / 'primary.json', [{'score': 99}])
        self.assertEqual(self.resume(checkpoint, ['count'])['values'], {'count': 1})

    def test_program_change_is_rejected_before_data_read(self):
        checkpoint, _ = self.capture()
        screen.mutate(self.root, 'source_change')
        with self.assertRaisesRegex(ValueError, 'source changed') as raised:
            self.resume(checkpoint, ['quality_pass'])
        self.assertEqual(raised.exception.resume_cost['observe_calls'], 1)

    def test_unmediated_io_and_unsupported_code_rejected_even_if_unselected(self):
        sources = [
            'import os\ndef produce(ctx):\n    return {"ok": True}\n',
            'def produce(ctx):\n    bad = open("secret")\n    return {"ok": True}\n',
            'def produce(ctx):\n    return {"ok": True if True else open("secret")}\n',
            'def produce(ctx):\n    return {"ok": ctx.__dict__}\n',
            'def produce(ctx):\n    return {"ok": (lambda: 1)()}\n',
            'def produce(ctx):\n    x = 1\n    x = 2\n    return {"ok": x}\n',
            'def produce(ctx):\n    return {"ok": 1, "ok": 2}\n',
            'def produce(ctx):\n    return {"ok": ctx.read_json(**{})}\n',
        ]
        for source in sources:
            with self.subTest(source=source), self.assertRaises(runtime.UnsupportedProgram):
                runtime.compile_program(source)

    def test_strict_data_errors_have_cost_and_no_successful_result(self):
        checkpoint, _ = self.capture()
        for payload in ['[{"score": 1, "score": 2}]', '[{"score": NaN}]', '[{"score": true}]', '[]']:
            (self.root / 'primary.json').write_text(payload)
            with self.subTest(payload=payload), self.assertRaises((ValueError, ZeroDivisionError)) as raised:
                self.resume(checkpoint, ['mean_score'])
            self.assertGreater(raised.exception.resume_cost['observe_calls'], 0)

    def test_no_retry_or_old_value_when_new_dependency_is_missing(self):
        checkpoint, _ = self.capture()
        screen.mutate(self.root, 'new_dependency_missing')
        with self.assertRaisesRegex(ValueError, 'present UTF-8') as raised:
            self.resume(checkpoint, ['quality_pass'])
        self.assertEqual(raised.exception.resume_cost['observe_calls'], 3)

    def test_dynamic_path_cannot_escape_the_declared_workspace(self):
        checkpoint, _ = self.capture()
        config = json.loads((self.root / 'config.json').read_text())
        config['primary'] = '../outside.json'
        screen.save(self.root / 'config.json', config)
        with self.assertRaisesRegex(ValueError, 'workspace-relative'):
            self.resume(checkpoint, ['quality_pass'])

    def test_checkpoint_history_and_out_of_scope_goals_rejected_before_io(self):
        checkpoint, _ = self.capture()
        with patch.object(runtime._Budget, 'observe', side_effect=AssertionError('must not read')):
            corrupt = copy.deepcopy(checkpoint)
            corrupt['body']['values']['quality_pass'] = False
            with self.assertRaisesRegex(ValueError, 'authentication'):
                self.resume(corrupt, ['quality_pass'])
            with self.assertRaisesRegex(ValueError, 'return keys'):
                self.resume(checkpoint, ['unrecorded_goal'])
            self.history.append({'role': 'user', 'content': 'edited archive'})
            with self.assertRaisesRegex(ValueError, 'history binding'):
                self.resume(checkpoint, ['quality_pass'])

    def test_two_pass_cost_is_cumulative_and_failure_is_explicit(self):
        checkpoint, _ = self.capture()
        with self.assertRaisesRegex(ValueError, 'budget exceeded'):
            self.resume(checkpoint, ['quality_pass'], limits={'files': 5})
        with patch.object(runtime, 'MAX_STEPS', 10):
            with self.assertRaisesRegex(ValueError, 'execution budget'):
                self.resume(checkpoint, ['quality_pass'])

    def test_race_between_validation_passes_rejected(self):
        checkpoint, _ = self.capture()
        observe = runtime._Budget.observe
        count = 0

        def changing(budget, *args, **kwargs):
            nonlocal count
            result = observe(budget, *args, **kwargs)
            count += 1
            if count == 3:
                screen.mutate(self.root, 'branch_switch')
            return result

        with patch.object(runtime._Budget, 'observe', changing):
            with self.assertRaisesRegex(ValueError, 'changed during'):
                self.resume(checkpoint, ['quality_pass'])

    def test_identical_selectors_deduplicate_per_pass(self):
        source = '''def produce(ctx):
    first = ctx.read_json("primary.json")
    second = ctx.read_json("primary.json")
    return {"same": first == second}
'''
        _, result = self.capture(source)
        self.assertEqual(result['cost']['observe_calls'], 4)  # source + data, twice

    def test_numeric_literal_object_cannot_impersonate_old_number(self):
        source = '''def produce(ctx):
    config = ctx.read_json("config.json")
    return {"answer": 1 / 2 if config["mode"] == "primary" else {"rational": [1, 2]}}
'''
        checkpoint, captured = self.capture(source)
        screen.mutate(self.root, 'branch_switch')
        result = self.resume(checkpoint, ['answer'])
        self.assertEqual(result['values'], captured['values'])  # Wire display alone is ambiguous.
        self.assertEqual(result['changed_outputs'], ['answer'])  # Typed identity is not.

    def test_randomized_numeric_outputs_match_independent_exact_oracle(self):
        self.capture()
        randomizer = random.Random(101516)
        for _ in range(30):
            scores = [randomizer.randrange(-100, 150) for _ in range(randomizer.randrange(1, 60))]
            screen.save(self.root / 'primary.json', [{'score': v} for v in scores])
            result = runtime.evaluate(self.root, 'analysis.py', ['quality_pass', 'mean_score'], key=screen.KEY)
            expected = Fraction(sum(scores), len(scores))
            wire = expected.numerator if expected.denominator == 1 else {'rational': [expected.numerator, expected.denominator]}
            self.assertEqual(result['values'], {'quality_pass': expected >= 80, 'mean_score': wire})

    def test_json_checkpoint_roundtrip_and_original_archive_unchanged(self):
        before = copy.deepcopy(self.history)
        checkpoint, _ = self.capture()
        checkpoint = json.loads(runtime.canonical(checkpoint))
        self.resume(checkpoint, ['quality_pass'])
        self.assertEqual(self.history, before)

    def test_complete_offline_screen_with_equal_strong_batch_payload(self):
        from experiments.program_resume.audit import audit
        output = Path(self.temp.name) / 'screen'
        result = screen.run(output)
        self.assertEqual(result['correct_cases'], 19)
        self.assertEqual(result['expected_errors'], 4)
        self.assertEqual(result['new_dependency_cases'], 4)
        self.assertEqual(result['model_calls'], 0)
        for row in result['cases']:
            if row['status'] == 'correct':
                self.assertEqual(row['current_payload_bytes'], row['strong_batch_payload_bytes'])
        self.assertEqual(audit(output)['status'], 'pass')


if __name__ == '__main__':
    unittest.main()
