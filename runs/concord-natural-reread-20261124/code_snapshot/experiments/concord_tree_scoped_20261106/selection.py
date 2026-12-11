"""Public-text heuristics for demand-local evidence selection.

No claim is made that lexical cues prove semantic necessity. Every retained
ancestor is logged with its reason; every explicit reference is followed to a
fixed point when the arm enables references. Query paragraphs are the declared
demand boundaries, not an unrestricted natural-language decomposition model.
"""
from collections import Counter, defaultdict
import math
import re

from experiments.concord_tree_generalization_20261106.selection import (
    MODES as OLD_MODES, project as old_project, render_nodes, validate_public, words)

NEW_MODES = ('demand_source_refs', 'demand_tree_full', 'demand_path_witness_refs',
             'demand_scoped_no_refs', 'demand_scoped_refs', 'global_scoped_refs')
MODES = OLD_MODES + NEW_MODES
OUTPUT_MARKER = 'Return exactly these answer keys:'
CONDITION = re.compile(
    r'\b(?:if|unless|when|except(?:ion|ions)?|only|require[sd]?|must|shall|'
    r'inherit(?:ed|ance|s)?|overrid(?:e|es|ing)|default|at least|at most|'
    r'no more|no less|before|after|no|never|cannot|can\'t|mustn\'t|shouldn\'t|'
    r'don\'t|doesn\'t|isn\'t|aren\'t|won\'t|not|without|provided|subject to)\b', re.I)


def features(text):
    sequence = words(text)
    return {('word', x) for x in sequence} | {('pair', a, b) for a, b in zip(sequence, sequence[1:])}


def query_demands(question):
    """Preserve every paragraph; remove only the explicit output-key suffix.

    The prefix on a line containing the suffix can itself be a demand. We do
    not guess that it is merely a shared instruction or silently drop it.
    """
    lines = [line.strip() for line in question.splitlines() if line.strip()]
    if not lines:
        raise ValueError('A nonempty public demand is required')
    shared = ''
    if OUTPUT_MARKER in lines[-1]:
        prefix, _keys = lines[-1].split(OUTPUT_MARKER, 1)
        lines[-1] = prefix.strip()
        if not lines[-1]:
            lines.pop()
    if not lines or any(not line for line in lines):
        raise ValueError('Output specification has no task demand')
    return lines, shared


def project(public, mode, budget):
    if mode in OLD_MODES:
        return old_project(public, mode, budget)
    by_id = validate_public(public)
    if mode not in NEW_MODES or type(budget) is not int or budget < 0:
        raise ValueError('Unknown scoped arm or invalid budget')
    demands, shared = query_demands(public['question'])
    if mode == 'global_scoped_refs':
        demands = ['\n'.join(demands)]
    use_refs = mode != 'demand_scoped_no_refs'
    nodes = public['nodes']
    order = {node['id']: index for index, node in enumerate(nodes)}
    own = {i: features(node['text']) for i, node in by_id.items()}
    df = Counter(feature for fs in own.values() for feature in fs)
    weights = {f: math.log(1 + (len(nodes) - count + .5) / (count + .5)) for f, count in df.items()}
    costs = {i: len(render_nodes(public, [i]).encode()) for i in by_id}
    paths, source_ids = {}, defaultdict(set)
    for node in nodes:
        i, chain, cursor = node['id'], [], node['id']
        while cursor is not None:
            chain.append(cursor)
            cursor = by_id[cursor]['parent']
        paths[i] = chain
        source_ids[node['source']].add(i)

    def linked(seeds):
        seen, pending = set(seeds), list(seeds)
        while pending:
            current = pending.pop()
            for ref in by_id[current]['refs']:
                if ref not in seen:
                    seen.add(ref)
                    pending.append(ref)
        return seen

    # Reference features may propose witnesses, but only features in the final
    # charged group are credited in ranking. no_refs ablates reference use in
    # both selection and ranking; it is not a payload-only ablation.
    source_views = {s: set().union(*(own[j] for j in linked(ids))) for s, ids in source_ids.items()}
    demand_features = [features(text) & weights.keys() for text in demands]
    intent = features(shared) & weights.keys()

    def score(fs):
        return math.fsum(weights[f] for f in sorted(fs))

    def add_parent_witnesses(anchor, query, retain_conditions, full):
        kept = {anchor}
        reasons = {anchor: {'anchor'}}
        covered = set(own[anchor])
        # Closest ancestors get first opportunity to supply a query feature.
        for parent in paths[anchor][1:]:
            why = set()
            if full:
                why.add('full_ancestor_ablation')
            if (query & own[parent]) - covered:
                why.add('new_query_feature')
            if use_refs and by_id[parent]['refs']:
                reference_features = set().union(*(own[j] for j in linked([parent])))
                if (query & reference_features) - covered:
                    why.add('reference_query_witness')
            if retain_conditions and CONDITION.search(by_id[parent]['text']):
                why.add('public_condition_cue')
            if why:
                kept.add(parent)
                reasons[parent] = why
                covered.update(own[parent])
        return kept, reasons

    def close_references(group, reasons, query, retain_conditions, full):
        group = set(group)
        reasons = {i: set(why) for i, why in reasons.items()}
        if use_refs:
            scanned = set()
            while group - scanned:
                current = min(group - scanned, key=order.get)
                scanned.add(current)
                for target in by_id[current]['refs']:
                    extra, why = add_parent_witnesses(target, query, retain_conditions, full)
                    group.update(extra)
                    for node_id, values in why.items():
                        reasons.setdefault(node_id, set()).update(values)
                    reasons.setdefault(target, set()).add('explicit_reference_from:' + current)
        return group, reasons

    def group_for(anchor, query):
        reasons = {}
        if mode == 'demand_source_refs':
            group = {anchor}
            reasons[anchor] = {'anchor'}
            source = by_id[anchor]['source']
            # Source witnesses use the exact same query features and costs as
            # scoped selection, without joining attributes across parent paths.
            group, reasons = close_references(group, reasons, query, True, False)
            missing = (query & source_views[source]) - set().union(*(own[i] for i in group))
            while missing:
                available = []
                for j in source_ids[source] - group:
                    trial, why = close_references(group | {j},
                                                  reasons | {j: {'source_query_witness'}}, query, True, False)
                    gained = missing & set().union(*(own[i] for i in trial))
                    marginal = sum(costs[i] for i in trial - group)
                    if gained:
                        available.append(((-score(gained) / max(marginal, 1), marginal, order[j]), trial, why))
                if not available:
                    raise AssertionError('Unrecoverable public source witness')
                _rank, group, reasons = min(available, key=lambda item: item[0])
                missing -= set().union(*(own[i] for i in group))
        else:
            group, reasons = add_parent_witnesses(
                anchor, query, mode != 'demand_path_witness_refs', mode == 'demand_tree_full')
        return close_references(group, reasons, query,
                                mode != 'demand_path_witness_refs', mode == 'demand_tree_full')

    proposals = []
    for query in demand_features:
        choices = []
        for anchor in by_id:
            local = own[anchor] & (query | intent)
            if not local:
                continue
            group, why = group_for(anchor, query | intent)
            routing = set().union(*(own[i] for i in group))
            choices.append({'anchor': anchor, 'group': group, 'reasons': why,
                            'route_score': score(query & routing),
                            'local_score': score(local), 'local_features': local})
        proposals.append(choices)

    selected, trace, used = set(), [], 0
    taken = [set() for _ in demands]
    local_covered = [set() for _ in demands]
    # Round-robin demands, re-evaluating actual marginal cost after every
    # choice. Later rounds require novel local features for that same demand;
    # a parent witness is not treated as already answering every sibling.
    while True:
        progressed = False
        for d, choices in enumerate(proposals):
            feasible = []
            for choice in choices:
                anchor = choice['anchor']
                if anchor in taken[d]:
                    continue
                new_local = choice['local_features'] - local_covered[d]
                if taken[d] and not new_local:
                    continue
                added = choice['group'] - selected
                marginal = sum(costs[i] for i in added)
                if used + marginal > budget:
                    continue
                rank = (-choice['route_score'], -score(new_local), marginal, order[anchor])
                feasible.append((rank, choice, added, marginal))
            if not feasible:
                continue
            _rank, choice, added, marginal = min(feasible, key=lambda item: item[0])
            anchor = choice['anchor']
            selected.update(added)
            used += marginal
            taken[d].add(anchor)
            local_covered[d].update(choice['local_features'])
            progressed = True
            trace.append({'demand': d, 'anchor': anchor,
                          'group': sorted(choice['group'], key=order.get),
                          'added': sorted(added, key=order.get),
                          'reasons': {i: sorted(why) for i, why in choice['reasons'].items()},
                          'incremental_bytes': marginal, 'used_bytes': used,
                          'route_score': choice['route_score'], 'local_score': choice['local_score']})
        if not progressed:
            break
    ids = [node['id'] for node in nodes if node['id'] in selected]
    raw = render_nodes(public, ids)
    if used != len(raw.encode()) or used > budget:
        raise AssertionError('Raw evidence charge mismatch')
    return {'mode': mode, 'budget': budget, 'selected_ids': ids, 'rendered': raw,
            'charged_bytes': used, 'trace': trace, 'demands': demands, 'shared_context': shared,
            'explicit_references_followed': use_refs,
            'ancestor_policy': 'Public lexical witnesses and condition cues; heuristic, not proof of necessity.',
            'routing_sees_public_references': use_refs,
            'demand_complete_claimed': False}
