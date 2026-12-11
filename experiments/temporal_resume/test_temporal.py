import copy
from pathlib import Path
import tempfile
import unittest

from experiments.script_resume import workflow
from experiments.temporal_resume import selector, screen, pilot


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.state = screen.capture(Path(cls.temp.name) / 'capture', 'changed')

    def project(self, query, **kwargs):
        s = self.state
        requirements = screen.contract(query, s)[0]
        return selector.project(s['history'], s['checkpoint'], s['anchors'], requirements,
                                kwargs.get('max_bytes', screen.MAX_VIEW_BYTES))

    def test_selects_first_and_departure_separately(self):
        _, first = self.project('study_first')
        _, departure = self.project('study_departure')
        self.assertNotEqual(set(first), set(departure))
        self.assertEqual(next(iter(first.values()))['snapshots']['first']['/latency_ms'], 120)
        self.assertEqual(next(iter(departure.values()))['snapshots']['departure']['/latency_ms'], 140)
        self.assertEqual(self.state['current']['study.json']['latency_ms'], 185)

    def test_coverage_policy_drops_a_required_sales_baseline(self):
        s = self.state
        requirements = screen.contract('sales_comparison', s)[0]
        old, _ = workflow.project(s['history'], s['checkpoint'], s['evidence'], 'evidence_clear')
        new, _ = self.project('sales_comparison')
        self.assertFalse(screen.check_coverage(old, s, requirements)['complete'])
        self.assertTrue(screen.check_coverage(new, s, requirements)['complete'])

    def test_current_only_needs_no_historical_fields(self):
        messages, selected = self.project('sales_current')
        self.assertEqual(selected, {})
        self.assertTrue(all(m['content'] == workflow.MARKER for m in messages if m['role'] == 'tool'))

    def test_all_queries_match_independent_strong_comparator(self):
        s = self.state
        for query in screen.QUERIES:
            with self.subTest(query=query):
                requirements = screen.contract(query, s)[0]
                actual, _ = self.project(query)
                baseline = selector.retrieval_baseline(s['history'], s['checkpoint'], s['anchors'], requirements, fields=True)
                self.assertEqual(actual, baseline)
                self.assertTrue(screen.check_coverage(actual, s, requirements)['complete'])

    def test_original_constraints_and_derived_prose_remain_unchanged(self):
        before = copy.deepcopy(self.state['history'])
        projected, _ = self.project('study_first')
        for old, new in zip(before, projected):
            if old['role'] != 'tool':
                self.assertEqual(old, new)
        self.assertEqual(before, self.state['history'])
        self.assertTrue(any('150 ms' in str(m['content']) for m in projected))
        self.assertTrue(any('当前评测满足' in str(m['content']) for m in projected))

    def test_budget_fails_without_truncating_required_evidence(self):
        with self.assertRaisesRegex(ValueError, 'exceeds byte budget'):
            self.project('sales_comparison', max_bytes=1)

    def test_missing_file_field_checkpoint_fail(self):
        s = self.state
        for need in [screen.need('missing.json', 'first', 'x'),
                     screen.need('study.json', 'first', 'missing'),
                     screen.need('study.json', 'missing', 'latency_ms')]:
            with self.subTest(need=need), self.assertRaises(ValueError):
                selector.project(s['history'], s['checkpoint'], s['anchors'], [need], screen.MAX_VIEW_BYTES)

    def test_tampered_archive_and_anchor_fail(self):
        s = self.state
        history = copy.deepcopy(s['history'])
        history[1]['content'] += ' changed'
        with self.assertRaisesRegex(ValueError, 'original history changed'):
            selector.project(history, s['checkpoint'], s['anchors'], [], screen.MAX_VIEW_BYTES)
        with self.assertRaisesRegex(ValueError, 'checkpoint must bind'):
            selector.project(s['history'], s['checkpoint'], {'first': 1}, [], screen.MAX_VIEW_BYTES)

    def test_duplicate_requirement_fails(self):
        s = self.state
        need = screen.need('study.json', 'first', 'latency_ms')
        with self.assertRaisesRegex(ValueError, 'duplicate requirement'):
            selector.project(s['history'], s['checkpoint'], s['anchors'], [need, need], screen.MAX_VIEW_BYTES)

    def test_pointer_escaping_and_array_boundaries(self):
        self.assertEqual(selector.pointer({'a/b': [{'~x': False}]}, '/a~1b/0/~0x'), False)
        self.assertEqual(selector.pointer({'': 7}, '/'), 7)
        for pointer in ['/a~2b', '/a/01', '/a/-', '/a/2', '/a/-1']:
            with self.subTest(pointer=pointer), self.assertRaises(ValueError):
                selector.pointer({'a': [1, 2]}, pointer)

    def test_unknown_format_is_an_error_not_a_text_fallback(self):
        s = self.state
        with self.assertRaises(ValueError):
            selector.project(s['history'], s['checkpoint'], s['anchors'],
                             [screen.need('clean_sales.py', 'first', 'total')], screen.MAX_VIEW_BYTES)

    def test_drift_modes_really_execute_or_reuse_scripts(self):
        for condition, expected in [('unchanged', 0), ('irrelevant_change', 1)]:
            state = screen.capture(Path(self.temp.name) / condition, condition)
            self.assertEqual(state['evidence']['cost']['script_runs'], expected)
            self.assertEqual(state['current']['summary.json']['total'], '158.50')
        self.assertEqual(self.state['evidence']['cost']['script_runs'], 2)
        self.assertEqual(self.state['current']['summary.json']['total'], '173.50')

    def test_missing_evidence_is_not_scored_as_a_correct_task(self):
        self.assertFalse(pilot.score('{"status":"missing_evidence","answer":null}', {'x': 1})[1])
        self.assertFalse(pilot.score('{"status":"ok","answer":{"x":2}}', {'x': 1})[1])
        self.assertTrue(pilot.score('{"status":"ok","answer":{"x":1}}', {'x': 1})[1])
        with self.assertRaisesRegex(ValueError, 'field types'):
            pilot.score('{"status":"ok","answer":{"x":true}}', {'x': 1})


if __name__ == '__main__':
    unittest.main()
