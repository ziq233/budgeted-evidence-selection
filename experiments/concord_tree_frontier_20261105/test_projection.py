"""Offline checks of partial expansion, shared controls and auditable scoring."""
import copy
import math
import unittest

from experiments.concord_tree_identity_20261105.projection import project as inherited_project
from .projection import MODES, project, source_navigation


def fixture(query, bodies=None):
    if bodies is None:
        bodies = [('Atlas', 'Old Atlas', ['north\n', 'limit 10\n']),
                  ('Boreal', 'Old Boreal', ['south\n', 'limit 20\n'])]
    stock = [{'role': 'system', 'content': 'Use current evidence.'},
             {'role': 'user', 'content': query}]
    parts, sources = {}, []
    for number, (title, aliases, leaves) in enumerate(bodies):
        source = f'corpus/{number}.txt'; sources.append(source)
        for leaf_number, text in enumerate([f'Title: {title}\nAliases: {aliases}\n', *leaves]):
            # Deliberately meaningless IDs: selectors may not read their semantics.
            block_id = f'arbitrary-{number}-{leaf_number}'
            stock.append({'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': block_id, 'type': 'function',
                 'function': {'name': 'read_excerpt', 'arguments': '{}'}}]})
            stock.append({'role': 'tool', 'tool_call_id': block_id, 'content': text})
            parts[len(stock)-1] = [{'block_id': block_id, 'text': text,
                'scope': {'transform': 'verbatim', 'sources': [(source, 'v1')]}}]
    stock.append({'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'inventory', 'type': 'function', 'function': {'name': 'list_sources', 'arguments': '{}'}}]})
    stock.append({'role': 'tool', 'tool_call_id': 'inventory',
                  'content': 'Available current sources:\n'+'\n'.join(sorted(sources))})
    return stock, parts


class FrontierTests(unittest.TestCase):
    def test_frozen_baseline_messages_remain_exact(self):
        stock, parts = fixture('Atlas limit')
        for mode in ('stock', 'identity_complete_nav', 'tree_nav'):
            for budget in (160, 5000):
                with self.subTest(mode=mode, budget=budget):
                    expected, old_stats = inherited_project(stock, parts, mode, budget)
                    sent, stats = project(stock, parts, mode, budget)
                    self.assertEqual(sent, expected)
                    self.assertEqual(stats['kept_positions'], old_stats['kept_positions'])
                    self.assertEqual(stats['charged_bytes'], old_stats['charged_bytes'])
                    self.assertEqual(stats['frontier_trace'], [])

    def test_identity_tokens_and_metadata_do_not_buy_identity_again(self):
        stock, parts = fixture('OLD—ATLAS limit')
        before = copy.deepcopy((stock, parts))
        for mode in MODES[3:]:
            sent, stats = project(stock, parts, mode, source_navigation(stock, parts)['extra_bytes']+9)
            self.assertEqual(stats['scoring_config']['query_tokens'], ['limit'])
            self.assertEqual(stats['scoring_config']['covered_identity_tokens'], ['atlas', 'old'])
            self.assertEqual(stats['frontier_trace'][0]['source'], 'corpus/0.txt')
            self.assertEqual(sent[7]['content'], 'limit 10\n')
            self.assertNotIn((3, 0), stats['kept_positions'])
        self.assertEqual((stock, parts), before)

    def test_partial_expansion_can_select_three_sources_without_source_quota(self):
        stock, parts = fixture('alpha beta gamma', [
            ('Atlas', '', ['alpha 10\n', 'unrelated filler\n']),
            ('Boreal', '', ['beta 20\n', 'unrelated filler\n']),
            ('Cirrus', '', ['gamma 30\n', 'unrelated filler\n'])])
        nav = source_navigation(stock, parts)
        budget = nav['extra_bytes']+len('alpha 10\nbeta 20\ngamma 30\n'.encode())
        for mode in ('flat_coverage_nav', 'tree_frontier_nav'):
            _, stats = project(stock, parts, mode, budget)
            self.assertEqual({step['source'] for step in stats['frontier_trace']},
                             {'corpus/0.txt', 'corpus/1.txt', 'corpus/2.txt'})
            self.assertEqual(len(stats['kept_positions']), 3)
            self.assertEqual(stats['frontier_termination']['reason'], 'budget_exhausted')

    def test_identity_span_preserves_later_fact_word_with_shared_source_match(self):
        stock, parts = fixture('For Acorn connection profile, give the connection timeout.', [
            ('Acorn connection profile', 'Old Acorn', ['connection timeout is 11\n']),
            ('Acorn connection profile', 'Other Acorn', ['connection timeout is 22\n'])])
        for mode in MODES[3:]:
            with self.subTest(mode=mode):
                _, stats = project(stock, parts, mode, 1000)
                self.assertEqual(set(stats['identity_matches']), {'corpus/0.txt', 'corpus/1.txt'})
                spans = [record['query_token_span'] for records in stats['identity_matches'].values()
                         for record in records]
                self.assertEqual(spans, [[1, 4], [1, 4]])
                self.assertEqual(stats['scoring_config']['covered_identity_tokens'],
                                 ['acorn', 'connection', 'profile'])
                self.assertEqual(stats['scoring_config']['query_tokens'],
                                 ['connection', 'give', 'timeout'])
                self.assertIn('connection', stats['scoring_config']['query_idf'])
                self.assertIn('connection', stats['frontier_trace'][0]['overlap_terms'])

    def test_overlap_gain_decays_globally_across_sources(self):
        stock, parts = fixture('limit', [('Atlas', '', ['limit 10\n']), ('Boreal', '', ['limit 20\n'])])
        _, stats = project(stock, parts, 'flat_coverage_nav', 1000)
        trace = stats['frontier_trace']
        self.assertEqual(len(trace), 2)
        self.assertNotEqual(trace[0]['source'], trace[1]['source'])
        self.assertAlmostEqual(trace[1]['gain'], trace[0]['gain']/2)
        self.assertEqual(trace[0]['term_counts_before'], {'limit': 0})
        self.assertEqual(trace[1]['term_counts_before'], {'limit': 1})
        self.assertEqual(stats['frontier_termination']['selected_term_counts'], {'limit': 2})

    def test_tree_parent_changes_only_leaf_competition_for_anonymous_scope(self):
        stock, parts = fixture('north limit')
        nav = source_navigation(stock, parts)
        budget = nav['extra_bytes']+len('north\nlimit 10\n'.encode())
        _, flat = project(stock, parts, 'flat_coverage_nav', budget)
        _, tree = project(stock, parts, 'tree_frontier_nav', budget)
        self.assertEqual(flat['identity_matches'], {})
        self.assertEqual(tree['identity_matches'], {})
        self.assertEqual(flat['scoring_config']['query_idf'], tree['scoring_config']['query_idf'])
        self.assertEqual(flat['frontier_trace'][0]['position'], [5, 0])
        self.assertEqual(tree['frontier_trace'][0]['position'], [5, 0])
        self.assertEqual(flat['frontier_trace'][1]['source'], 'corpus/1.txt')
        self.assertEqual(tree['frontier_trace'][1]['source'], 'corpus/0.txt')
        self.assertEqual(flat['frontier_trace'][1]['parent_factor'], 1)
        self.assertEqual(tree['frontier_trace'][1]['parent_factor'], 2)
        self.assertEqual(tree['scoring_config']['query_tokens'], ['limit', 'north'])

    def test_flat_and_tree_share_all_metadata_candidates_and_byte_costs(self):
        stock, parts = fixture('north limit')
        nav = source_navigation(stock, parts)
        directories = []
        for mode in MODES[1:]:
            sent, stats = project(stock, parts, mode, nav['extra_bytes']+30)
            directories.append(sent[-1]['content'])
            self.assertEqual(stats['navigation'], nav)
            self.assertEqual(stats['navigation_bytes'], nav['extra_bytes'])
            self.assertEqual(stats['body_budget'], 30)
            self.assertLessEqual(stats['charged_bytes'], nav['extra_bytes']+30)
            for old, new in zip(stock, sent):
                self.assertEqual({k:v for k,v in old.items() if k!='content'},
                                 {k:v for k,v in new.items() if k!='content'})
            for i, j in stats['kept_positions']:
                self.assertEqual(sent[i]['content'], parts[i][j]['text'])
        self.assertEqual(set(directories), {nav['content']})

    def test_trace_scores_recompute_from_public_idf_counts_cost_and_parent(self):
        stock, parts = fixture('north limit')
        _, stats = project(stock, parts, 'tree_frontier_nav', 1000)
        counts, used = {}, 0
        for step in stats['frontier_trace']:
            gain = sum(stats['scoring_config']['query_idf'][term]/(1+counts.get(term, 0))
                       for term in step['overlap_terms'])
            self.assertAlmostEqual(step['gain'], gain)
            self.assertAlmostEqual(step['density'], gain/step['cost_bytes'])
            self.assertAlmostEqual(step['rank_score'], step['density']*step['parent_factor'])
            i, j = step['position']
            self.assertEqual(step['cost_bytes'], len(parts[i][j]['text'].encode()))
            self.assertEqual(step['used_bytes_before'], used)
            used += step['cost_bytes']
            self.assertEqual(step['used_bytes_after'], used)
            for term in step['overlap_terms']:
                counts[term] = counts.get(term, 0)+1
        self.assertEqual(used, stats['old_kept_bytes'])
        # Six leaves, two containing 'limit': standard inherited BM25 IDF.
        self.assertAlmostEqual(stats['scoring_config']['query_idf']['limit'], math.log(1+(6-2+.5)/(2+.5)))

    def test_zero_gain_and_byte_constraints_have_distinct_explicit_termination(self):
        stock, parts = fixture('unobservedword')
        nav = source_navigation(stock, parts)
        for mode in ('flat_coverage_nav', 'tree_frontier_nav'):
            _, stats = project(stock, parts, mode, 1000)
            self.assertEqual(stats['frontier_termination']['reason'], 'no_positive_gain')
            self.assertEqual(stats['kept_positions'], [])
            self.assertTrue(all(row['normalized_mean'] == 0 for row in stats['ranking_diagnostics']))
            _, stats = project(stock, parts, mode, nav['extra_bytes'])
            self.assertEqual(stats['frontier_termination']['reason'], 'budget_exhausted')
            _, stats = project(stock, parts, mode, nav['extra_bytes']+1)
            self.assertEqual(stats['frontier_termination']['reason'], 'remaining_blocks_exceed_budget')
            with self.assertRaisesRegex(ValueError, 'exceeds the shared'):
                project(stock, parts, mode, nav['extra_bytes']-1)

    def test_no_label_or_block_id_semantics_enter_selection(self):
        stock, parts = fixture('north limit')
        expected = project(stock, parts, 'tree_frontier_nav', 200)
        for entries in parts.values():
            for entry in entries:
                entry['block_id'] = 'gold-answer-scope-target-header'
                entry['evaluator'] = {'required': True, 'answer': 'LEAK'}
        actual = project(stock, parts, 'tree_frontier_nav', 200)
        self.assertEqual(actual, expected)
        self.assertNotIn('LEAK', actual[0][-1]['content'])

    def test_invalid_metadata_versions_and_observations_are_errors(self):
        for corruption in ('aliases', 'version', 'body'):
            stock, parts = fixture('north limit')
            if corruption == 'aliases':
                stock[3]['content'] = parts[3][0]['text'] = 'Title: Atlas\n'
            elif corruption == 'version':
                parts[5][0]['scope']['sources'] = [('corpus/0.txt', 'v2')]
            else:
                parts[5][0]['text'] += 'not actually observed'
            for mode in MODES[3:]:
                with self.subTest(corruption=corruption, mode=mode), self.assertRaises(ValueError):
                    project(stock, parts, mode, 200)


if __name__ == '__main__':
    unittest.main()
