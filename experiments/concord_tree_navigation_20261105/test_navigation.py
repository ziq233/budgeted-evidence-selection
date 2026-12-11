"""No-network checks for public source identity preservation and shared cost."""
import copy
import unittest

from .projection import project_navigation, source_navigation


def part(identity, text, source, version='v1'):
    return {'block_id': identity, 'text': text,
            'scope': {'transform': 'verbatim', 'sources': [(source, version)]}}


def fixture():
    entries = [
        part('a-title', 'Source: corpus/a.txt\nPlan Aster: service overview.\n', 'corpus/a.txt'),
        part('a-cost', 'Source: corpus/a.txt\nCost is 97 USD and dispatch takes 5 days.\n', 'corpus/a.txt'),
        part('b-title', 'Source: corpus/b.txt\nTitle: Birch archive\n', 'corpus/b.txt'),
        part('b-cost', 'Source: corpus/b.txt\nCost is 31 USD and dispatch takes 8 days.\n', 'corpus/b.txt'),
    ]
    stock = [
        {'role': 'system', 'content': 'Use current evidence.'},
        {'role': 'user', 'content': 'Aster cost and dispatch'},
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'old'}]},
        {'role': 'tool', 'tool_call_id': 'old', 'content': ''.join(p['text'] for p in entries)},
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'inventory'}]},
        {'role': 'tool', 'tool_call_id': 'inventory',
         'content': 'Available current sources:\ncorpus/a.txt\ncorpus/b.txt'},
    ]
    return stock, {3: entries}


def replace_text(stock, parts, index, text):
    parts[3][index]['text'] = text
    stock[3]['content'] = ''.join(p['text'] for p in parts[3])


class NavigationTests(unittest.TestCase):
    def test_only_observed_identity_is_retained_not_body_or_metadata(self):
        stock, parts = fixture()
        parts[3][0]['evaluator'] = {'answer': 'SECRET-LABEL', 'title': 'FAKE-TITLE'}
        result = source_navigation(stock, parts)
        self.assertEqual(result['titles'], {'corpus/a.txt': 'Plan Aster',
                                           'corpus/b.txt': 'Birch archive'})
        self.assertEqual(result['versions'], {'corpus/a.txt': 'v1', 'corpus/b.txt': 'v1'})
        self.assertNotIn('97', result['content'])
        self.assertNotIn('SECRET-LABEL', result['content'])
        self.assertNotIn('FAKE-TITLE', result['content'])
        changed = copy.deepcopy(stock)
        changed[1]['content'] = 'A different question about Birch'
        self.assertEqual(source_navigation(changed, parts), result)

    def test_missing_or_contradictory_titles_raise(self):
        stock, parts = fixture()
        replace_text(stock, parts, 2, 'Source: corpus/b.txt\nNo identity is stated.\n')
        with self.assertRaisesRegex(ValueError, 'explicit identity header'):
            source_navigation(stock, parts)
        stock, parts = fixture()
        replace_text(stock, parts, 1, 'Title: Different identity\nCost is 97 USD.\n')
        with self.assertRaisesRegex(ValueError, 'Conflicting titles'):
            source_navigation(stock, parts)

    def test_mixed_versions_or_multisource_observation_raise(self):
        stock, parts = fixture()
        parts[3][1]['scope']['sources'] = [('corpus/a.txt', 'v2')]
        with self.assertRaisesRegex(ValueError, 'Conflicting source versions'):
            source_navigation(stock, parts)
        stock, parts = fixture()
        parts[3][0]['scope']['sources'].append(('corpus/b.txt', 'v1'))
        with self.assertRaisesRegex(ValueError, 'one explicit source'):
            source_navigation(stock, parts)

    def test_missing_version_raises(self):
        stock, parts = fixture()
        parts[3][0]['scope']['sources'] = [('corpus/a.txt', '')]
        with self.assertRaisesRegex(ValueError, 'current source and version'):
            source_navigation(stock, parts)

    def test_unmanaged_text_cannot_supply_managed_identity(self):
        stock, parts = fixture()
        parts[3][0]['scope'] = None
        with self.assertRaisesRegex(ValueError, 'explicit identity header'):
            source_navigation(stock, parts)

    def test_latest_inventory_must_exactly_match_observed_sources(self):
        stock, parts = fixture()
        stock[-1]['content'] += '\ncorpus/unobserved.txt'
        with self.assertRaisesRegex(ValueError, 'explicit current source inventory'):
            source_navigation(stock, parts)

    def test_all_navigation_arms_share_directory_and_exact_budget_charge(self):
        stock, parts = fixture()
        before = copy.deepcopy((stock, parts))
        navigation = source_navigation(stock, parts)
        expected_delta = len(navigation['content'].encode())-len(stock[-1]['content'].encode())
        self.assertGreater(expected_delta, 0)
        self.assertEqual(navigation['extra_bytes'], expected_delta)
        directories = []
        for mode in ('flat', 'tree', 'flat_complete'):
            with self.subTest(mode=mode):
                sent, stats = project_navigation(stock, parts, mode, 150)
                self.assertEqual(stats['body_budget'], 150-expected_delta)
                self.assertEqual(stats['charged_bytes'], stats['old_kept_bytes']+expected_delta)
                self.assertLessEqual(stats['charged_bytes'], 150)
                self.assertEqual(sent[-1]['content'], navigation['content'])
                directories.append(sent[-1]['content'])
                for old, new in zip(stock, sent):
                    self.assertEqual({k:v for k,v in old.items() if k!='content'},
                                     {k:v for k,v in new.items() if k!='content'})
                self.assertEqual(sent[1], stock[1])
        self.assertEqual(len(set(directories)), 1)
        self.assertEqual((stock, parts), before)

    def test_directory_over_budget_errors_without_silent_truncation(self):
        stock, parts = fixture()
        navigation = source_navigation(stock, parts)
        for mode in ('flat', 'tree', 'flat_complete'):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, 'exceed the shared'):
                    project_navigation(stock, parts, mode, navigation['extra_bytes']-1)

    def test_unicode_directory_charge_uses_utf8_not_character_count(self):
        stock, parts = fixture()
        replace_text(stock, parts, 2, 'Source: corpus/b.txt\nTitle: 档案方案乙\n')
        navigation = source_navigation(stock, parts)
        delta = len(navigation['content'].encode('utf-8'))-len(stock[-1]['content'].encode('utf-8'))
        self.assertEqual(navigation['extra_bytes'], delta)
        self.assertGreater(delta, len(navigation['content'])-len(stock[-1]['content']))

    def test_public_projection_mismatch_raises(self):
        stock, parts = fixture()
        parts[3][1]['text'] += 'Not present in the actual observation.'
        with self.assertRaisesRegex(ValueError, 'differs from current backing blocks'):
            project_navigation(stock, parts, 'tree', 150)

    def test_exact_navigation_budget_keeps_no_old_body_but_full_identity(self):
        stock, parts = fixture()
        navigation = source_navigation(stock, parts)
        for mode in ('flat', 'tree', 'flat_complete'):
            with self.subTest(mode=mode):
                sent, stats = project_navigation(stock, parts, mode, navigation['extra_bytes'])
                self.assertEqual(stats['old_kept_bytes'], 0)
                self.assertEqual(stats['body_budget'], 0)
                self.assertEqual(sent[-1]['content'], navigation['content'])
                self.assertNotIn('Cost is 97 USD', sent[3]['content'])


if __name__ == '__main__':
    unittest.main()
