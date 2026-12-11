"""Select individual current leaves across source branches under one budget.

The two coverage arms share metadata, identity priority, IDF weights, global
term-count diminishing returns, candidates, and byte costs. Only the tree arm
multiplies each leaf's marginal density by 1 + its normalized parent score.
There is no task classifier, domain vocabulary, fixed source count, gold-label
access, or automatic replacement policy. Missing metadata remains an error.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from experiments.concord_demand.projection import STOP_WORDS, candidate_blocks, scores_for
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_identity_20261105.projection import (
    _render, identity_matches, normalize, project as inherited_project,
    source_navigation,
)


MODES = ('stock', 'identity_complete_nav', 'tree_nav', 'identity_flat_nav',
         'flat_coverage_nav', 'tree_frontier_nav')
BASELINES = frozenset(('stock', 'identity_complete_nav', 'tree_nav'))


def _words(text):
    return [term for term in normalize(text) if term not in STOP_WORDS]


def _body_view(text):
    """Metadata-only scoring removal; raw observations and cost stay intact."""
    return '\n'.join(line for line in text.splitlines()
                     if not line.startswith(('Title:', 'Aliases:')))


def _scoring(candidates, question, navigation):
    matches = identity_matches(question, navigation, include_aliases=True)
    normalized_query = normalize(question)
    # Shared identities can match the same span for multiple sources. Mask the
    # union of positions once, never every occurrence of an identity's words:
    # a later occurrence can be part of the requested fact (e.g. connection
    # timeout after a title containing the word connection).
    identity_positions = {position for records in matches.values() for record in records
                          for position in range(*record['query_token_span'])}
    identity_tokens = {normalized_query[position] for position in identity_positions}
    query_tokens = sorted({term for position, term in enumerate(normalized_query)
                           if position not in identity_positions and term not in STOP_WORDS})
    views = [{**candidate, 'text': ' '.join(_words(_body_view(candidate['text'])))}
             for candidate in candidates]
    scores = scores_for(views, ' '.join(query_tokens))
    word_sets = [set(candidate['text'].split()) for candidate in views]
    df = Counter(term for words in word_sets for term in words)
    n = len(candidates)
    weights = {term: math.log(1+(n-df[term]+.5)/(df[term]+.5)) for term in query_tokens}
    overlaps = [sorted(words & set(query_tokens)) for words in word_sets]
    branches = defaultdict(list)
    for index, candidate in enumerate(candidates):
        branches[candidate['branch']].append(index)
    means = {}
    for branch, indices in branches.items():
        top = sorted((scores[index] for index in indices), reverse=True)[:3]
        means[branch] = sum(top)/len(top)
    largest = max(means.values(), default=0.0)
    parents = {}
    for branch, indices in branches.items():
        source, version = candidates[indices[0]]['scope']['sources'][0]
        normalized = means[branch]/largest if largest > 0 else 0.0
        parents[branch] = {'branch': branch, 'source': source, 'version': version,
            'mean_top3_score': means[branch], 'normalized_mean': normalized,
            'tree_factor': 1+normalized, 'candidate_indices': indices}
    return {'matches': matches, 'identity_tokens': sorted(identity_tokens),
            'query_tokens': query_tokens, 'scores': scores, 'weights': weights,
            'overlaps': overlaps, 'parents': parents}


def _select(candidates, scoring, mode, budget):
    remaining, selected, counts, trace = set(range(len(candidates))), [], Counter(), []
    used = 0
    coverage = mode != 'identity_flat_nav'

    def values(index):
        candidate = candidates[index]
        gain = (sum(scoring['weights'][term]/(1+counts[term])
                    for term in scoring['overlaps'][index]) if coverage
                else scoring['scores'][index])
        density = gain/candidate['bytes']
        factor = (scoring['parents'][candidate['branch']]['tree_factor']
                  if mode == 'tree_frontier_nav' else 1.0)
        rank_score = density*factor if coverage else scoring['scores'][index]
        source = candidate['scope']['sources'][0][0]
        matched = source in scoring['matches']
        rank = (not matched, -rank_score, -scoring['scores'][index],
                -candidate['position'][0], candidate['position'][1])
        return gain, density, factor, rank_score, matched, rank

    while remaining:
        affordable = [index for index in remaining if candidates[index]['bytes'] <= budget-used]
        if not affordable:
            reason = 'budget_exhausted' if used == budget else 'remaining_blocks_exceed_budget'
            break
        positive = [index for index in affordable if values(index)[0] > 0] if coverage else affordable
        if not positive:
            reason = 'no_positive_gain'
            break
        index = min(positive, key=lambda item: values(item)[-1])
        gain, density, factor, rank_score, matched, _ = values(index)
        candidate = candidates[index]
        source, version = candidate['scope']['sources'][0]
        before = {term: counts[term] for term in scoring['overlaps'][index]}
        trace.append({'step': len(selected)+1, 'candidate_index': index,
            'position': list(candidate['position']), 'branch': candidate['branch'],
            'source': source, 'version': version, 'identity_matched': matched,
            'gain': gain, 'density': density, 'parent_factor': factor,
            'rank_score': rank_score, 'leaf_bm25': scoring['scores'][index],
            'cost_bytes': candidate['bytes'], 'used_bytes_before': used,
            'used_bytes_after': used+candidate['bytes'],
            'remaining_bytes_after': budget-used-candidate['bytes'],
            'overlap_terms': scoring['overlaps'][index], 'term_counts_before': before})
        selected.append(index); remaining.remove(index); used += candidate['bytes']
        counts.update(scoring['overlaps'][index])
    else:
        reason = 'all_candidates_selected'
    blocked = [index for index in remaining if candidates[index]['bytes'] > budget-used]
    termination = {'reason': reason, 'remaining_bytes': budget-used,
        'unselected_blocks': len(remaining), 'budget_blocked_blocks': len(blocked),
        'budget_blocked_positive_gain_blocks': sum(values(index)[0] > 0 for index in blocked),
        'selected_term_counts': dict(sorted(counts.items()))}
    return selected, trace, termination


def project(stock, parts, mode, budget=2400):
    if mode not in MODES or type(budget) is not int or budget < 0:
        raise ValueError('Invalid frontier arm or shared evidence budget')
    if mode in BASELINES:
        sent, stats = inherited_project(stock, parts, mode, budget)
        return sent, {**stats, 'frontier_trace': [],
            'frontier_termination': {'reason': 'inherited_baseline'},
            'scoring_config': {'policy': 'unchanged_inherited_projection',
                               'metadata_scoring': 'unchanged', 'partial_expansion': False}}

    navigation = source_navigation(stock, parts)
    body_budget = budget-navigation['extra_bytes']
    if body_budget < 0:
        raise ValueError('Identity directory exceeds the shared evidence budget')
    candidates, newest = candidate_blocks(stock, parts)
    questions = [message.get('content') for message in stock if message.get('role') == 'user']
    if not questions or any(not isinstance(question, str) for question in questions):
        raise ValueError('Expected explicit textual user query')
    scoring = _scoring(candidates, '\n'.join(questions), navigation)
    selected, trace, termination = _select(candidates, scoring, mode, body_budget)
    sent, stats = _render(stock, parts, candidates, selected, body_budget)
    sent[navigation['inventory_index']]['content'] = navigation['content']
    for original, projected in zip(stock, sent):
        if {k: v for k, v in original.items() if k != 'content'} != {
                k: v for k, v in projected.items() if k != 'content'}:
            raise AssertionError('Frontier changed message role or tool protocol')
        if original['role'] not in ('system', 'tool') and original != projected:
            raise AssertionError('Frontier changed query or assistant history')
    stats = {**stats, 'method': mode, 'navigation': navigation,
        'navigation_bytes': navigation['extra_bytes'], 'body_budget': body_budget,
        'budget_old_evidence_bytes': body_budget, 'shared_budget': budget,
        'charged_bytes': stats['old_kept_bytes']+navigation['extra_bytes'],
        'newest_tool_index': newest, 'candidate_blocks': len(candidates),
        'source_branches': len(scoring['parents']),
        'old_available_bytes': sum(candidate['bytes'] for candidate in candidates),
        'identity_matches': scoring['matches'], 'scores': scoring['scores'],
        'traversal_order': selected,
        'ranking_diagnostics': [scoring['parents'][branch] for branch in sorted(scoring['parents'])],
        'stock_bytes': len(canonical(stock)), 'projected_bytes': len(canonical(sent)),
        'frontier_trace': trace, 'frontier_termination': termination,
        'scoring_config': {
            'policy': mode, 'partial_expansion': True,
            'normalization': 'NFKC; casefold; Unicode alphanumeric words; inherited generic stop words',
            'metadata_scoring': 'Remove Title/Aliases lines only from scoring view; raw blocks and bytes unchanged',
            'identity_query_mask': 'Mask the union of matched query token-span positions, preserving identical words outside those spans',
            'covered_identity_tokens': scoring['identity_tokens'],
            'query_tokens': scoring['query_tokens'], 'query_idf': scoring['weights'],
            'identity_priority': 'Matched public Title/Alias source first; every other source remains eligible',
            'leaf_gain': ('Static metadata-stripped BM25; zero-score affordable leaves remain eligible'
                          if mode == 'identity_flat_nav' else 'sum(query_idf[t] / (1 + global_selected_block_count[t]))'),
            'ranking': ('identity priority, descending BM25, original position tie-break'
                        if mode == 'identity_flat_nav' else
                        'identity priority, descending gain/raw_UTF8_bytes * parent_factor, descending BM25, original position tie-break'),
            'parent_factor': ('1 + parent top3-mean BM25 / maximum parent top3-mean; all-zero means factor 1'
                              if mode == 'tree_frontier_nav' else '1'),
            'parent_coefficient': 1, 'count_scope': 'Global across all selected sources',
            'positive_gain_stop': mode != 'identity_flat_nav',
        }}
    if stats['charged_bytes'] > budget:
        raise AssertionError('Frontier exceeded shared evidence allowance')
    if stats['old_kept_bytes'] != sum(step['cost_bytes'] for step in trace):
        raise AssertionError('Frontier trace and retained byte costs differ')
    return sent, stats
