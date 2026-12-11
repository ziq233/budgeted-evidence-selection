import random
import unittest

from .core import Context, Interval, SourceTree
from .fixtures import build


def fake(spec, inputs):
    return spec['id'] + '\n' + '\n'.join(x['text'] for x in inputs)


class TreeRepairTests(unittest.TestCase):
    def test_overlap_tree_matches_source_indexed_flat(self):
        rng = random.Random(20261023)
        entries = {'a': [Interval(str(i), rng.randrange(1000), 0) for i in range(300)]}
        entries['a'] = [Interval(x.id, x.start, x.start + rng.randrange(1, 80)) for x in entries['a']]
        tree = SourceTree(entries)
        for _ in range(100):
            start = rng.randrange(1100)
            end = start + rng.randrange(0, 60)
            for shift in [False, True]:
                self.assertEqual(tree.query('a', start, end, 'flat', shift)[0],
                                 tree.query('a', start, end, 'tree', shift)[0])

    def test_lazy_repairs_demanded_closure_and_keeps_unrelated_stale(self):
        for case in build():
            seed = Context(case['before'], case['specs'])
            seed.prepare(fake)
            flat, tree = seed.clone(), seed.clone()
            a = flat.update(case['after'], seed.versions, 'flat')
            b = tree.update(case['after'], seed.versions, 'tree')
            self.assertEqual(a['affected_derived'], b['affected_derived'])
            expected = set(a['affected_derived']) & seed.closure(case['target'])
            p = flat.repair('dependency_lazy', case['target'], fake)
            q = tree.repair('dependency_lazy', case['target'], fake)
            self.assertEqual(p, q)
            self.assertEqual(set(q), expected)
            self.assertEqual(flat.records, tree.records)
            self.assertFalse(tree.stale_by_versions() & tree.closure(case['target']))
            self.assertTrue(tree.stale_by_versions() - tree.closure(case['target']))
            self.assertFalse(any(x in expected for x in tree.stale_by_versions()))

    def test_eager_and_full_rebuild_are_distinct_controls(self):
        case = build()[0]
        seed = Context(case['before'], case['specs']); seed.prepare(fake)
        for policy, expected_count in [('rebuild_all', 6), ('dependency_eager', 4), ('dependency_lazy', 2)]:
            c = seed.clone(); c.update(case['after'], seed.versions)
            self.assertEqual(len(c.repair(policy, case['target'], fake)), expected_count)

    def test_no_change_does_not_invalidate_or_repair(self):
        case = build()[0]
        c = Context(case['before'], case['specs']); c.prepare(fake)
        change = c.update(case['before'], c.versions)
        self.assertEqual(change['affected_derived'], [])
        self.assertEqual(c.repair('dependency_lazy', case['target'], fake), [])

    def test_concord_control_has_current_raw_evidence_but_old_derived_notes(self):
        case = build()[0]
        c = Context(case['before'], case['specs']); c.prepare(fake)
        old = c.records[case['target']]['text']
        c.update(case['after'], c.versions, propagate=False)
        evidence = c.final_evidence(case['target'])
        self.assertEqual(c.records[case['target']]['text'], old)
        self.assertIn(case['target'], c.stale_by_versions())
        for source in evidence['current_sources']:
            self.assertEqual(source['text'], case['after'][source['id']])

    def test_diamond_dependencies_and_multi_update(self):
        specs = [{'id': 'a', 'inputs': ['s'], 'instruction': ''},
                 {'id': 'b', 'inputs': ['s'], 'instruction': ''},
                 {'id': 'c', 'inputs': ['a', 'b'], 'instruction': ''}]
        c = Context({'s': 'v1'}, specs); c.prepare(fake)
        for version in ['v2', 'v3']:
            change = c.update({'s': version}, c.versions)
            self.assertEqual(change['affected_derived'], ['a', 'b', 'c'])
            self.assertEqual(c.repair('dependency_lazy', 'c', fake), ['a', 'b', 'c'])
            self.assertEqual(c.stale_by_versions(), set())

    def test_cycle_missing_source_and_version_mismatch_are_errors(self):
        with self.assertRaises(ValueError):
            Context({'s': 'v'}, [{'id': 'a', 'inputs': ['a'], 'instruction': ''}])
        c = Context({'s': 'v'}, [{'id': 'a', 'inputs': ['s'], 'instruction': ''}]); c.prepare(fake)
        with self.assertRaises(ValueError): c.update({}, c.versions)
        with self.assertRaises(ValueError): c.update({'s': 'v2'}, {'s': 'wrong'})
        c.update({'s': 'v2'}, c.versions)
        with self.assertRaises(ValueError): c.input('a')

    def test_recorded_edges_equal_consumed_inputs(self):
        case = build()[0]
        c = Context(case['before'], case['specs']); c.prepare(fake)
        from_reads = {(r['input'], r['consumer']) for r in c.read_trace}
        from_index = {(parent, child) for parent, children in c.reverse.items() for child in children}
        self.assertEqual(from_reads, from_index)
        self.assertEqual(len(from_reads), 8)


if __name__ == '__main__': unittest.main()
