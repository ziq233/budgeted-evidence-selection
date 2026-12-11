"""Public-identity routing with identical charged navigation across five arms.

Identity matching uses only observed Title/Aliases lines and the public query.
It adds a leading match bit to the existing source-branch ranking; unmatched
branches still participate in the same ordering. No labels, source reads,
summaries, domain vocabulary, retries, or missing-metadata substitutions occur.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import unicodedata

from experiments.concord_demand.projection import (
    GUIDE, candidate_blocks, project as original_project, scores_for,
)
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_synthetic_20261105.screen import completion_project


MODES = ('stock', 'flat_complete_nav', 'tree_nav', 'title_complete_nav',
         'identity_complete_nav', 'identity_tree_nav')


def normalize(text):
    """Unicode word tokens: NFKC, casefold, punctuation/whitespace boundaries."""
    if not isinstance(text, str):
        raise ValueError('Identity matching requires textual values')
    folded = unicodedata.normalize('NFKC', text).casefold()
    return tuple(''.join(c if c.isalnum() else ' ' for c in folded).split())


def source_navigation(stock, parts):
    """Extract required explicit metadata from current, provenance-bound text."""
    candidates, newest = candidate_blocks(stock, parts)
    titles, aliases, versions, observed = {}, {}, {}, set()
    for entries in parts.values():
        for part in entries:
            scope = part['scope']
            if scope is None or not part['text']:
                continue
            if len(scope['sources']) != 1:
                raise ValueError('Identity navigation requires one source per observation')
            source, version = scope['sources'][0]
            if not isinstance(source, str) or not source or not isinstance(version, str) or not version:
                raise ValueError('Identity navigation requires an explicit source and current version')
            if source in versions and versions[source] != version:
                raise ValueError('Conflicting current versions for observed source')
            observed.add(source); versions[source] = version
            for line in part['text'].splitlines():
                if line.startswith('Title:'):
                    title = line[len('Title:'):].strip()
                    if not title or not normalize(title):
                        raise ValueError('Empty or non-word source Title')
                    if source in titles and titles[source] != title:
                        raise ValueError('Conflicting Title metadata for observed source')
                    titles[source] = title
                elif line.startswith('Aliases:'):
                    raw = line[len('Aliases:'):].strip()
                    values = [a.strip() for a in raw.split(';')] if raw else []
                    if any(not a or not normalize(a) for a in values):
                        raise ValueError('Empty or non-word item in semicolon-separated Aliases')
                    if source in aliases and aliases[source] != values:
                        raise ValueError('Conflicting Aliases metadata for observed source')
                    aliases[source] = values
    if not observed or set(titles) != observed or set(aliases) != observed:
        raise ValueError('Every observed source requires explicit Title and Aliases lines')
    for candidate in candidates:
        source, version = candidate['scope']['sources'][0]
        if source not in versions or version != versions[source]:
            raise ValueError('Candidate position is not bound to the current navigation version')
    old = 'Available current sources:\n'+'\n'.join(sorted(observed))
    if newest < 0 or stock[newest]['content'] != old:
        raise ValueError('Expected exact current source inventory as newest tool observation')
    content = 'Available current sources:\n'+'\n'.join(
        f'{source} | Title: {titles[source]} | Aliases: {"; ".join(aliases[source])}'
        for source in sorted(observed))
    return {'titles': titles, 'aliases': aliases, 'versions': versions,
            'inventory_index': newest, 'content': content,
            'extra_bytes': len(content.encode('utf-8'))-len(old.encode('utf-8'))}


def identity_matches(question, navigation, include_aliases):
    """Longest nonoverlapping token spans; keep every identity sharing a span."""
    query = normalize(question)
    spans = defaultdict(list)
    for source in sorted(navigation['titles']):
        identities = [('title', navigation['titles'][source])]
        if include_aliases:
            identities += [('alias', alias) for alias in navigation['aliases'][source]]
        for kind, identity in identities:
            tokens = normalize(identity)
            for start in range(len(query)-len(tokens)+1):
                end = start+len(tokens)
                if query[start:end] == tokens:
                    match = {'source': source, 'kind': kind, 'text': identity,
                             'normalized_tokens': list(tokens), 'query_token_span': [start, end]}
                    if match not in spans[start, end]:
                        spans[start, end].append(match)
    occupied, result = set(), defaultdict(list)
    for start, end in sorted(spans, key=lambda span: (-(span[1]-span[0]), span[0], span[1])):
        positions = set(range(start, end))
        if positions & occupied:
            continue
        occupied.update(positions)
        for match in sorted(spans[start, end], key=lambda item: (item['source'], item['kind'], item['text'])):
            result[match['source']].append({k: v for k, v in match.items() if k != 'source'})
    return dict(sorted(result.items()))


def _order(candidates, scores, method, matches):
    """Exact inherited lexical order after one public-identity priority bit."""
    def block_rank(k):
        candidate = candidates[k]
        return (-scores[k], -candidate['position'][0], candidate['position'][1])

    branches = defaultdict(list)
    for k, candidate in enumerate(candidates):
        branches[candidate['branch']].append(k)
    records = []
    for branch, indices in branches.items():
        source, version = candidates[indices[0]]['scope']['sources'][0]
        ranked = sorted(indices, key=block_rank)
        top = sorted((scores[k] for k in indices), reverse=True)[:3]
        mean = sum(top)/len(top)
        matched = source in matches
        if method == 'tree':
            original_rank = (-mean, -max(candidates[k]['position'][0] for k in indices), branch)
        else:
            # Original completion visits the branch owning the best remaining
            # globally ranked block, then all of that branch's ranked blocks.
            original_rank = block_rank(ranked[0])
        rank_key = (not matched, *original_rank)
        records.append({'branch': branch, 'source': source, 'version': version,
            'aggregation': 'mean_top3' if method == 'tree' else 'max_block',
            'identity_matched': matched, 'max_score': scores[ranked[0]],
            'mean_top3_score': mean, 'rank_key': list(rank_key),
            'candidate_indices': ranked,
            'positions': [list(candidates[k]['position']) for k in ranked]})
    records.sort(key=lambda record: tuple(record['rank_key']))
    return [k for record in records for k in record['candidate_indices']], records


def _render(stock, parts, candidates, order, budget):
    kept, used = set(), 0
    for k in order:
        candidate = candidates[k]
        if used+candidate['bytes'] <= budget:
            kept.add(candidate['position']); used += candidate['bytes']
    omitted = {c['position'] for c in candidates}-kept
    sent = copy.deepcopy(stock)
    for i, entries in parts.items():
        hidden = [p for j, p in enumerate(entries) if (i, j) in omitted]
        if hidden:
            sources = sorted({source for p in hidden for source, _ in p['scope']['sources']})
            sent[i]['content'] = ''.join(p['text'] for j, p in enumerate(entries)
                                        if (i, j) not in omitted)+'\n[Not loaded from: '+'; '.join(sources)+']\n'
    if omitted:
        if sent[0].get('role') != 'system' or not isinstance(sent[0].get('content'), str):
            raise ValueError('Expected initial system instructions')
        sent[0]['content'] += GUIDE
    return sent, {'active': bool(omitted), 'kept_positions': sorted(kept),
                  'omitted_positions': sorted(omitted), 'old_kept_bytes': used}


def project(stock, parts, mode, budget=2400):
    if mode not in MODES or type(budget) is not int or budget < 0:
        raise ValueError('Invalid identity projection arm or shared evidence budget')
    navigation = source_navigation(stock, parts)
    candidates, newest = candidate_blocks(stock, parts)
    questions = [message.get('content') for message in stock if message.get('role') == 'user']
    if not questions or any(not isinstance(question, str) for question in questions):
        raise ValueError('Expected explicit textual user query')
    question = '\n'.join(questions)
    navigation_bytes = 0 if mode == 'stock' else navigation['extra_bytes']
    body_budget = budget-navigation_bytes
    if body_budget < 0:
        raise ValueError('Identity directory exceeds the shared evidence budget')
    matches, diagnostics, scores, order = {}, [], [], []
    if mode == 'stock':
        sent, stats = original_project(stock, parts, 'stock', budget)
    else:
        if mode == 'title_complete_nav':
            matches = identity_matches(question, navigation, include_aliases=False)
        elif mode in ('identity_complete_nav', 'identity_tree_nav'):
            matches = identity_matches(question, navigation, include_aliases=True)
        scores = scores_for(candidates, question)
        method = 'tree' if mode in ('tree_nav', 'identity_tree_nav') else 'complete'
        order, diagnostics = _order(candidates, scores, method, matches)
        if mode == 'tree_nav':
            sent, stats = original_project(stock, parts, 'tree', body_budget)
            if stats['traversal_order'] != order:
                raise AssertionError('Tree diagnostics differ from inherited ranking')
        elif mode == 'flat_complete_nav':
            sent, stats = completion_project(stock, parts, body_budget)
        else:
            sent, stats = _render(stock, parts, candidates, order, body_budget)
        sent[navigation['inventory_index']]['content'] = navigation['content']
    kept = set(map(tuple, stats['kept_positions']))
    available = {candidate['position'] for candidate in candidates}
    for i, message in enumerate(stock):
        if {k: v for k, v in sent[i].items() if k != 'content'} != {
                k: v for k, v in message.items() if k != 'content'}:
            raise AssertionError('Projection changed message role or tool protocol')
        if message['role'] not in ('system', 'tool') and sent[i] != message:
            raise AssertionError('Projection changed public query or assistant history')
    stats = {**stats, 'method': mode, 'navigation': navigation,
        'navigation_bytes': navigation_bytes, 'body_budget': body_budget,
        'budget_old_evidence_bytes': body_budget, 'shared_budget': budget,
        'charged_bytes': stats['old_kept_bytes']+navigation_bytes,
        'newest_tool_index': newest, 'candidate_blocks': len(candidates),
        'source_branches': len({c['branch'] for c in candidates}),
        'old_available_bytes': sum(c['bytes'] for c in candidates),
        'omitted_positions': sorted(available-kept),
        'identity_matches': matches, 'ranking_diagnostics': diagnostics,
        'scores': scores, 'traversal_order': order,
        'stock_bytes': len(canonical(stock)), 'projected_bytes': len(canonical(sent))}
    if mode != 'stock' and stats['charged_bytes'] > budget:
        raise AssertionError('Identity navigation exceeded shared evidence allowance')
    return sent, stats
