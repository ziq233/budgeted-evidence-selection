import copy
from types import SimpleNamespace
import unittest

from .projection import GUIDE, NativeProjection, candidate_blocks, choose, project
from experiments.concord_tree_native.projection import observation_parts


def part(text, source='doc-a', version='v1', block='block-a', scope=True):
    return {'text': text, 'scope': {'transform': 'verbatim', 'sources': [(source, version)]}
            if scope else None, 'block_id': block}


def fixture():
    entries = [part('alpha relevant fact.\n' * 30),
               part('beta unrelated fact.\n' * 30, 'doc-b', block='block-b')]
    stock = [{'role': 'system', 'content': 'Rules'}, {'role': 'user', 'content': 'alpha fact'},
        {'role': 'tool', 'tool_call_id': 'old', 'content': ''.join(p['text'] for p in entries)},
        {'role': 'assistant', 'content': 'Reasoning', 'tool_calls': [{'id': 'new'}]},
        {'role': 'tool', 'tool_call_id': 'new', 'content': 'Newest evidence.\r\n记录'}]
    return stock, {2: entries, 4: [part(stock[4]['content'], 'doc-c')]}


class ProjectionTests(unittest.TestCase):
    def test_stock_is_exact_and_inputs_never_mutated(self):
        stock, parts = fixture(); old = copy.deepcopy((stock, parts))
        self.assertEqual(project(stock, parts, 'stock', 0)[0], stock)
        for mode in ('flat', 'tree'):
            project(stock, parts, mode, 650)
        self.assertEqual((stock, parts), old)

    def test_budget_newest_protocol_catalog_and_raw_text(self):
        for mode in ('flat', 'tree'):
            stock, parts = fixture(); result, stats = project(stock, parts, mode, 650)
            self.assertLessEqual(stats['old_kept_bytes'], 650)
            self.assertEqual(result[4], stock[4]); self.assertEqual(result[3], stock[3])
            self.assertIn(parts[2][0]['text'], result[2]['content'])
            self.assertNotIn(parts[2][1]['text'], result[2]['content'])
            self.assertIn('[Not loaded from: doc-b]', result[2]['content'])
            self.assertEqual(result[0]['content'], stock[0]['content'] + GUIDE)

    def test_small_history_needs_no_catalog_or_guide(self):
        stock, parts = fixture()
        self.assertEqual(project(stock, parts, 'tree', 10000)[0], stock)

    def test_unmanaged_and_refresh_notice_unchanged(self):
        stock, parts = fixture()
        parts[2][1]['scope'] = None
        stock.append({'role': 'system', 'content': 'Refresh required: stale source.'})
        result, _ = project(stock, parts, 'flat', 0)
        self.assertIn(parts[2][1]['text'], result[2]['content'])
        self.assertEqual(stock[-1], result[-1])

    def test_full_source_and_version_define_branches(self):
        stock, parts = fixture()
        parts[2][1]['scope']['sources'] = [('doc-a', 'v2')]
        c, _ = candidate_blocks(stock, parts)
        self.assertNotEqual(c[0]['branch'], c[1]['branch'])
        parts[2][1]['scope']['sources'] = [('doc-a', 'v1'), ('doc-b', 'v1')]
        c, _ = candidate_blocks(stock, parts)
        self.assertNotEqual(c[0]['branch'], c[1]['branch'])

    def test_omitted_evidence_retrieved_as_latest_is_fully_visible(self):
        stock, parts = fixture()
        hidden = parts[2][1]['text']
        old, _ = project(stock, parts, 'tree', 650)
        self.assertNotIn(hidden, old[2]['content'])
        stock.append({'role': 'tool', 'tool_call_id': 'read-again', 'content': hidden})
        parts[5] = [part(hidden, 'doc-b')]
        new, _ = project(stock, parts, 'tree', 650)
        self.assertEqual(new[5], stock[5])

    def test_invalid_block_not_reintroduced(self):
        stock, parts = fixture()
        valid = SimpleNamespace(content='current', source_set=(), id='good',
            is_mutable_block=lambda: True, is_valid=lambda: True)
        stale = SimpleNamespace(content='STALE SECRET FACT', source_set=(), id='bad',
            is_mutable_block=lambda: True, is_valid=lambda: False)
        runtime = SimpleNamespace(get_block=lambda k: {'good': valid, 'bad': stale}[k])
        stock[2]['content'] = 'current'
        actual = observation_parts(stock, runtime, {'old': ('good', 'bad')})
        self.assertEqual(actual[2], [{'text': 'current', 'scope': None, 'block_id': 'good'}])
        self.assertNotIn('STALE SECRET FACT', str(project(stock, actual, 'tree', 0)))

    def test_scope_not_model_guess_and_errors_are_not_suppressed(self):
        stock, parts = fixture(); parts[2][0]['text'] += 'bad'
        with self.assertRaises(ValueError): project(stock, parts, 'flat')
        stock, parts = fixture(); parts[2][0]['scope']['sources'] = []
        with self.assertRaises(ValueError): project(stock, parts, 'tree')
        with self.assertRaises(ValueError): choose([], '', 'unknown', 10)

    def test_tree_policy_can_differ_from_flat_under_identical_budget(self):
        # A has the strongest single hit but weak siblings; B has two strong hits.
        candidates = [
            {'position': (2, i), 'text': t, 'bytes': 100, 'branch': b}
            for i, (t, b) in enumerate([
                ('alpha alpha beta beta', 'A'), ('unrelated words', 'A'),
                ('other unrelated words', 'A'), ('alpha beta topic', 'B'),
                ('alpha beta topic', 'B')])]
        flat, fs, _ = choose(candidates, 'alpha beta', 'flat', 100)
        tree, ts, _ = choose(candidates, 'alpha beta', 'tree', 100)
        self.assertEqual(fs, ts); self.assertNotEqual(flat, tree)


if __name__ == '__main__':
    unittest.main()
