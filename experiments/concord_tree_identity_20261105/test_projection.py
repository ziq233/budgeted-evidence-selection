"""No-network tests for generic public-identity routing and equal information."""
import copy
import unittest

from experiments.concord_demand.projection import project as original_project
from experiments.concord_tree_synthetic_20261105.screen import completion_project
from .projection import MODES, identity_matches, normalize, project, source_navigation


def fixture(query='What is the cost for LEGACY—PLUS?', duplicate=False):
    definitions = [
        ('corpus/a.txt', 'R2', 'Legacy Basic', 'Cost is 71 USD. Dispatch takes 8 days.'),
        ('corpus/b.txt', 'R2 Plus', 'Legacy Plus; Shared Name', 'Cost is 43 USD. Dispatch takes 4 days.'),
        ('corpus/c.txt', 'Orion', 'Shared Name', 'Cost cost cost dispatch dispatch policy policy.'),
    ]
    if duplicate:
        definitions[2] = ('corpus/c.txt', 'R2 Plus', 'Shared Name', definitions[2][3])
    stock = [{'role': 'system', 'content': 'Use current evidence.'},
             {'role': 'user', 'content': query}]
    parts = {}
    for source, title, aliases, body in definitions:
        for suffix, text in [('header', f'Title: {title}\nAliases: {aliases}\n'), ('fact', body+'\n')]:
            identity = source+'-'+suffix
            stock.append({'role': 'assistant', 'content': None,
                          'tool_calls': [{'id': identity, 'type': 'function',
                                          'function': {'name': 'read_excerpt', 'arguments': '{}'}}]})
            stock.append({'role': 'tool', 'tool_call_id': identity, 'content': text})
            parts[len(stock)-1] = [{'block_id': identity, 'text': text,
                'scope': {'transform': 'verbatim', 'sources': [(source, 'v1')]}}]
    stock.append({'role': 'assistant', 'content': None,
                  'tool_calls': [{'id': 'inventory', 'type': 'function',
                                  'function': {'name': 'list_sources', 'arguments': '{}'}}]})
    stock.append({'role': 'tool', 'tool_call_id': 'inventory',
                  'content': 'Available current sources:\n'+'\n'.join(d[0] for d in definitions)})
    return stock, parts


def replace(stock, parts, index, text):
    stock[index]['content'] = text
    parts[index][0]['text'] = text


class IdentityProjectionTests(unittest.TestCase):
    def test_normalization_and_longest_nested_identity(self):
        stock, parts = fixture('Cost for Ｒ２ — PLUS?')
        navigation = source_navigation(stock, parts)
        self.assertEqual(normalize('  Ｒ２—Plus\t'), ('r2', 'plus'))
        matches = identity_matches(stock[1]['content'], navigation, False)
        self.assertEqual(set(matches), {'corpus/b.txt'})
        self.assertEqual(matches['corpus/b.txt'][0]['query_token_span'], [2, 4])
        self.assertEqual(identity_matches('R20', navigation, False), {})
        self.assertEqual(identity_matches('R2Plus', navigation, False), {})

    def test_shared_span_keeps_all_sources_and_separate_occurrences(self):
        stock, parts = fixture('R2 Plus and R2', duplicate=True)
        navigation = source_navigation(stock, parts)
        self.assertEqual(set(identity_matches(stock[1]['content'], navigation, False)),
                         {'corpus/a.txt', 'corpus/b.txt', 'corpus/c.txt'})
        shared = identity_matches('SHARED-name', navigation, True)
        self.assertEqual(set(shared), {'corpus/b.txt', 'corpus/c.txt'})
        self.assertEqual(shared['corpus/b.txt'][0]['query_token_span'],
                         shared['corpus/c.txt'][0]['query_token_span'])

    def test_alias_priority_uses_public_metadata_only(self):
        stock, parts = fixture()
        parts[3][0]['evaluator'] = {'title': 'LEGACY PLUS', 'answer': 'SECRET'}
        stock_before, parts_before = copy.deepcopy((stock, parts))
        _, titles = project(stock, parts, 'title_complete_nav', 300)
        _, identities = project(stock, parts, 'identity_complete_nav', 300)
        self.assertEqual(titles['identity_matches'], {})
        self.assertEqual(set(identities['identity_matches']), {'corpus/b.txt'})
        self.assertEqual(identities['ranking_diagnostics'][0]['source'], 'corpus/b.txt')
        self.assertTrue(identities['ranking_diagnostics'][0]['identity_matched'])
        self.assertNotIn('SECRET', identities['navigation']['content'])
        self.assertEqual((stock, parts), (stock_before, parts_before))

    def test_all_five_arms_have_identical_navigation_charge_and_protocol(self):
        stock, parts = fixture()
        navigation = source_navigation(stock, parts)
        directories = []
        for mode in MODES[1:]:
            with self.subTest(mode=mode):
                sent, stats = project(stock, parts, mode, 300)
                directories.append(sent[-1]['content'])
                self.assertEqual(stats['navigation_bytes'], navigation['extra_bytes'])
                self.assertEqual(stats['body_budget'], 300-navigation['extra_bytes'])
                self.assertEqual(stats['charged_bytes'], stats['old_kept_bytes']+navigation['extra_bytes'])
                self.assertLessEqual(stats['charged_bytes'], 300)
                for old, new in zip(stock, sent):
                    self.assertEqual({k: v for k, v in old.items() if k != 'content'},
                                     {k: v for k, v in new.items() if k != 'content'})
                self.assertEqual(sent[1], stock[1])
        self.assertEqual(set(directories), {navigation['content']})
        sent, stats = project(stock, parts, 'stock', 0)
        self.assertEqual(sent, stock)
        self.assertEqual(stats['navigation_bytes'], 0)
        self.assertGreater(stats['old_kept_bytes'], 0)

    def test_old_baselines_equal_original_rank_and_projection(self):
        stock, parts = fixture('cost dispatch policy')
        navigation = source_navigation(stock, parts)
        for budget in (navigation['extra_bytes'], 300, 5000):
            remaining = budget-navigation['extra_bytes']
            for mode, function in [('tree_nav', lambda: original_project(stock, parts, 'tree', remaining)),
                                   ('flat_complete_nav', lambda: completion_project(stock, parts, remaining))]:
                with self.subTest(mode=mode, budget=budget):
                    expected, original_stats = function()
                    expected[-1]['content'] = navigation['content']
                    sent, stats = project(stock, parts, mode, budget)
                    self.assertEqual(sent, expected)
                    self.assertEqual(stats['kept_positions'], original_stats['kept_positions'])
                    self.assertEqual(stats['old_kept_bytes'], original_stats['old_kept_bytes'])

    def test_unmatched_identity_has_exact_old_selection_without_error_recovery(self):
        stock, parts = fixture('cost dispatch policy')
        for budget in (300, 5000):
            for new, old in [('title_complete_nav', 'flat_complete_nav'),
                             ('identity_complete_nav', 'flat_complete_nav'),
                             ('identity_tree_nav', 'tree_nav')]:
                with self.subTest(mode=new, budget=budget):
                    sent, stats = project(stock, parts, new, budget)
                    expected, baseline = project(stock, parts, old, budget)
                    self.assertEqual(sent, expected)
                    self.assertEqual(stats['identity_matches'], {})
                    self.assertEqual(stats['traversal_order'], baseline['traversal_order'])

    def test_matched_sources_keep_lexical_ranking_and_every_unmatched_branch(self):
        stock, parts = fixture('Shared Name cost policy')
        for mode, aggregation in [('identity_complete_nav', 'max_block'),
                                  ('identity_tree_nav', 'mean_top3')]:
            _, stats = project(stock, parts, mode, 300)
            ranking = stats['ranking_diagnostics']
            self.assertEqual({row['source'] for row in ranking[:2]}, {'corpus/b.txt', 'corpus/c.txt'})
            self.assertTrue(all(row['identity_matched'] for row in ranking[:2]))
            self.assertEqual(ranking[-1]['source'], 'corpus/a.txt')
            self.assertEqual({row['aggregation'] for row in ranking}, {aggregation})
            self.assertEqual(sorted(stats['traversal_order']), list(range(6)))
            for row in ranking:
                self.assertEqual(row['version'], 'v1')
                for index, position in zip(row['candidate_indices'], row['positions']):
                    self.assertEqual(parts[position[0]][position[1]]['scope']['sources'], [(row['source'], 'v1')])

    def test_metadata_missing_conflicting_or_malformed_raises(self):
        invalid = ['Title: R2\n', 'Aliases: Legacy Basic\n', 'Title:\nAliases:\n',
                   'Title: R2\nAliases: Basic;;Legacy\n', 'Title: R2\nAliases: !!!\n']
        for text in invalid:
            stock, parts = fixture(); replace(stock, parts, 3, text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                project(stock, parts, 'identity_tree_nav', 300)
        for extra in ('Title: Other\n', 'Aliases: Different\n'):
            stock, parts = fixture()
            replace(stock, parts, 5, stock[5]['content']+extra)
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'Conflicting'):
                source_navigation(stock, parts)

    def test_explicit_empty_aliases_and_repeated_identical_metadata_are_valid(self):
        stock, parts = fixture()
        replace(stock, parts, 3, 'Title: R2\nAliases:\n')
        replace(stock, parts, 5, stock[5]['content']+'Title: R2\nAliases:\n')
        self.assertEqual(source_navigation(stock, parts)['aliases']['corpus/a.txt'], [])

    def test_versions_provenance_observation_and_inventory_are_strict(self):
        for corruption in ('version', 'multisource', 'missing_version', 'unmanaged', 'observation', 'inventory'):
            stock, parts = fixture()
            if corruption == 'version':
                parts[5][0]['scope']['sources'] = [('corpus/a.txt', 'v2')]
            elif corruption == 'multisource':
                parts[3][0]['scope']['sources'].append(('corpus/b.txt', 'v1'))
            elif corruption == 'missing_version':
                parts[3][0]['scope']['sources'] = [('corpus/a.txt', '')]
            elif corruption == 'unmanaged':
                parts[3][0]['scope'] = None
            elif corruption == 'observation':
                parts[3][0]['text'] += 'unobserved text'
            else:
                stock[-1]['content'] += '\ncorpus/unobserved.txt'
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                project(stock, parts, 'identity_tree_nav', 300)

    def test_directory_budget_zero_body_and_unicode_bytes(self):
        stock, parts = fixture()
        replace(stock, parts, 3, 'Title: 方案甲\nAliases: 旧方案甲\n')
        navigation = source_navigation(stock, parts)
        extra = len(navigation['content'].encode())-len(stock[-1]['content'].encode())
        self.assertEqual(navigation['extra_bytes'], extra)
        self.assertGreater(extra, len(navigation['content'])-len(stock[-1]['content']))
        for mode in MODES[1:]:
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, 'exceeds the shared'):
                    project(stock, parts, mode, extra-1)
                sent, stats = project(stock, parts, mode, extra)
                self.assertEqual(stats['body_budget'], 0)
                self.assertEqual(stats['old_kept_bytes'], 0)
                self.assertEqual(sent[-1]['content'], navigation['content'])


if __name__ == '__main__':
    unittest.main()
