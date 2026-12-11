"""Preserve distinct query items instead of one global bag of words.

The public contract is an explicitly numbered multi-item question. Item
numbers and numeric measurements are not retrieval features; their original
text remains in the model input. Relation extraction is unchanged.

Flat scores each complete component. Routed selection first ranks the source
using each item's discriminative terms, then selects evidence within it.
Routing witnesses are charged and retained, including a descriptor in a
separate header. This is a source-aware policy, not proof that a tree data
structure is uniquely needed to implement it.
"""
from collections import Counter, defaultdict
import math
import re

from experiments.concord_demand.projection import STOP_WORDS, candidate_blocks
from experiments.concord_tree_binding_20261105.projection import body, public_components, project as previous
from experiments.concord_tree_identity_20261105.projection import source_navigation, identity_matches, normalize, _render

NEW_MODES = ('item_flat_bundle', 'item_routed_bundle')
MODES = ('stock', 'identity_complete_nav', 'flat_bundle_nav', 'tree_bundle_nav') + NEW_MODES
ITEM = re.compile(r'^\s*\d+[.)]\s+(.+?)\s*$')


def query_items(question):
    items, remainder = [], []
    for line in question.splitlines():
        match = ITEM.match(line)
        if match:
            items.append(match.group(1))
        elif line.strip():
            remainder.append(line)
    if not items:
        raise ValueError('Item selector requires explicit numbered query items')
    return items, '\n'.join(remainder)


def words(text):
    return {word for word in normalize(text) if word not in STOP_WORDS and not word.isdecimal()}


def _masked_words(item, matches):
    tokens = normalize(item)
    mask = {i for entries in matches.values() for entry in entries
            for i in range(*entry['query_token_span'])}
    return {word for i, word in enumerate(tokens)
            if i not in mask and word not in STOP_WORDS and not word.isdecimal()}


def project(stock, parts, mode, budget=2400):
    if mode not in MODES:
        raise ValueError('Unknown item-selection arm')
    if mode not in NEW_MODES:
        return previous(stock, parts, mode, budget)
    if type(budget) is not int or budget < 0:
        raise ValueError('Invalid evidence budget')
    nav = source_navigation(stock, parts)
    allowance = budget-nav['extra_bytes']
    if allowance < 0:
        raise ValueError('Navigation exceeds evidence budget')
    candidates, _ = candidate_blocks(stock, parts)
    question = '\n'.join(m['content'] for m in stock if m['role'] == 'user')
    items, instruction = query_items(question)
    components, edges = public_components(candidates)
    component_words = [set().union(*(words(body(candidates[i]['text'])) for i in group))
                       for group in components]
    costs = [sum(candidates[i]['bytes'] for i in group) for group in components]
    source_groups = defaultdict(list)
    for k, group in enumerate(components):
        branches = {candidates[i]['branch'] for i in group}
        if len(branches) != 1:
            raise ValueError('Cross-source component')
        source_groups[next(iter(branches))].append(k)
    source_words = {s: set().union(*(component_words[k] for k in ks)) for s, ks in source_groups.items()}
    source_df = Counter(word for ws in source_words.values() for word in ws)
    n = len(source_words)
    weights = {word: math.log(1+(n-count+.5)/(count+.5)) for word, count in source_df.items()}
    intent = words(instruction)
    matches = [identity_matches(item, nav, include_aliases=True) for item in items]
    item_words = [_masked_words(item, matched) for item, matched in zip(items, matches)]
    # Terms appearing in every source do not distinguish source identity.
    discriminative = [{w for w in ws if 0 < source_df.get(w, 0) < n} for ws in item_words]

    def overlap(query, view):
        return sum(weights[w] for w in query & view)

    def source_path(branch):
        k = source_groups[branch][0]
        return candidates[components[k][0]]['scope']['sources'][0][0]

    proposals = []
    for item_index, query in enumerate(item_words):
        choices = []
        for branch, ks in sorted(source_groups.items()):
            path = source_path(branch)
            identity = int(path in matches[item_index])
            if matches[item_index] and not identity:
                continue
            route_query = discriminative[item_index]
            for k in ks:
                chosen = {k}
                route = overlap(route_query, component_words[k])
                if mode == 'item_routed_bundle':
                    route = overlap(route_query, source_words[branch])
                    # Keep the evidence that justified routing. No unseen
                    # source descriptors or uncharged parent summaries.
                    missing = (route_query & source_words[branch])-component_words[k]
                    while missing:
                        available = [j for j in ks if j not in chosen and missing & component_words[j]]
                        if not available:
                            raise AssertionError('Public route witness is missing')
                        j = min(available, key=lambda j: (-overlap(missing, component_words[j])/costs[j], costs[j], j))
                        chosen.add(j)
                        missing -= component_words[j]
                # Routing witnesses prove source identity; they are not a
                # bonus for retaining unrelated starting components.
                local = overlap(query | intent, component_words[k])
                cost = sum(costs[j] for j in chosen)
                if local <= 0:
                    continue
                rank = (-identity, -route, -local, cost, tuple(sorted(chosen)))
                choices.append({'item': item_index, 'components': sorted(chosen), 'source': path,
                                'identity': identity, 'route_score': route, 'local_score': local,
                                'cost': cost, 'rank': rank})
        choices.sort(key=lambda value: value['rank'])
        proposals.append(choices)

    # One independent demand per explicit item. Select its best affordable
    # complete unit before revisiting already served items. Public query order
    # is an explicit tie-break; it is not evaluator target order.
    selected_components, trace, used = set(), [], 0
    served = []
    for item_index, choices in enumerate(proposals):
        feasible = []
        for choice in choices:
            added = set(choice['components'])-selected_components
            cost = sum(costs[k] for k in added)
            if cost <= allowance-used:
                feasible.append((choice, added, cost))
        if not feasible:
            served.append(False)
            trace.append({'item': item_index+1, 'status': 'no_affordable_public_match'})
            continue
        choice, added, cost = feasible[0]
        selected_components.update(added)
        used += cost
        served.append(True)
        trace.append({'item': item_index+1, 'status': 'selected', 'source': choice['source'],
                      'components': choice['components'], 'incremental_bytes': cost, 'used_bytes': used,
                      'route_score': choice['route_score'], 'local_score': choice['local_score']})
    selected = [i for k in sorted(selected_components) for i in components[k]]
    sent, stats = _render(stock, parts, candidates, selected, allowance)
    sent[nav['inventory_index']]['content'] = nav['content']
    if stats['old_kept_bytes'] != used or used+nav['extra_bytes'] > budget:
        raise AssertionError('Item-selection budget mismatch')
    stats.update({'method': mode, 'navigation': nav, 'navigation_bytes': nav['extra_bytes'],
                  'body_budget': allowance, 'shared_budget': budget, 'charged_bytes': used+nav['extra_bytes'],
                  'dependency_edges': edges, 'components': [[list(candidates[i]['position']) for i in group] for group in components],
                  'query_items': items, 'discriminative_terms': [sorted(ws) for ws in discriminative],
                  'item_trace': trace, 'has_public_candidate': served,
                  'policy': 'Per-item public lexical matching; identity then item descriptor coverage then local query coverage; fixed query order; retain and charge routing witnesses.',
                  'numeric_terms_used_for_retrieval': False, 'source_updates_tested': False})
    return sent, stats
