"""Public sibling-header contrasts and an explicit stopping-rule ablation.

Contrasts are lexical routing constraints, not a semantic exclusivity proof.
Only a single differing nonnumeric header token under a common prefix is
recognized. Unrecognized, absent and multiply named branches remain ambiguous.
References are followed as explicit dependencies even across routed branches.
"""
from collections import Counter, defaultdict
import math
import re

from experiments.concord_tree_scoped_20261106.selection import (
    features, query_demands, project as previous_project, render_nodes, validate_public)

BASE_MODES = ('full', 'flat_bm25', 'source_bundle', 'whole_source',
              'tree_path_closure', 'demand_path_witness_refs', 'demand_tree_full')
NEW_MODES = ('branch_fill_only_refs', 'branch_rank_refs', 'branch_bound_refs', 'branch_title_refs')
MODES = BASE_MODES + NEW_MODES


def header_tokens(text):
    header = re.split(r'[.!?\n]', text, maxsplit=1)[0]
    return tuple(re.findall(r"[a-z][a-z0-9_-]*|\d+", header.casefold()))


def branch_bindings(public, query):
    """Infer same-parent header frames from public text alone.

    A frame such as ('environment', '*') has observed alternatives. Only an
    explicitly mentioned alternative constrains routing; numeric quantities,
    identical headers and leading-token field names do not create bindings.
    """
    children = defaultdict(list)
    for node in public['nodes']:
        children[node['parent']].append(node)
    query_words = set(re.findall(r"[a-z][a-z0-9_-]*|\d+", query.casefold()))
    bindings = []
    for parent, siblings in children.items():
        frames = defaultdict(list)
        for node in siblings:
            tokens = header_tokens(node['text'])
            for position in range(1, len(tokens)):
                if tokens[position].isdigit():
                    continue
                pattern = tokens[:position] + ('*',) + tokens[position + 1:]
                frames[pattern].append((node['id'], tokens[position]))
        for pattern, entries in sorted(frames.items()):
            alternatives = {value for _, value in entries}
            matched = alternatives & query_words
            if len(alternatives) < 2 or not matched:
                continue
            allowed = [node_id for node_id, value in entries if value in matched]
            bindings.append({'parent': parent, 'frame': list(pattern),
                             'members': [node_id for node_id, _ in entries],
                             'allowed': allowed, 'matched_terms': sorted(matched)})
    return bindings


def project(public, mode, budget):
    if mode in BASE_MODES:
        return previous_project(public, mode, budget)
    by_id = validate_public(public)
    if mode not in NEW_MODES or type(budget) is not int or budget < 0:
        raise ValueError('Unknown branch arm or invalid budget')
    demands, shared = query_demands(public['question'])
    nodes = public['nodes']
    order = {node['id']: j for j, node in enumerate(nodes)}
    own = {node_id: features(node['text']) for node_id, node in by_id.items()}
    counts = Counter(f for fs in own.values() for f in fs)
    weights = {f: math.log(1 + (len(nodes) - n + .5) / (n + .5)) for f, n in counts.items()}
    costs = {node_id: len(render_nodes(public, [node_id]).encode()) for node_id in by_id}
    paths, descendants = {}, defaultdict(set)
    for node_id in by_id:
        chain, cursor = [], node_id
        while cursor is not None:
            chain.append(cursor)
            descendants[cursor].add(node_id)
            cursor = by_id[cursor]['parent']
        paths[node_id] = chain
    use_binding = mode != 'branch_fill_only_refs'
    require_novel = mode in ('branch_rank_refs', 'branch_title_refs')
    whole_branch = mode == 'branch_title_refs'
    bindings = [branch_bindings(public, demand) if use_binding else [] for demand in demands]

    def score(fs):
        return math.fsum(weights[f] for f in sorted(fs))

    def route(anchor, constraints):
        path = set(paths[anchor])
        witnesses, conflicts = set(), []
        for constraint in constraints:
            crossed = path & set(constraint['members'])
            permitted = set(constraint['allowed'])
            if crossed - permitted:
                conflicts.append(sorted(crossed - permitted, key=order.get))
            witnesses.update(crossed & permitted)
        return witnesses, conflicts

    def linked(seeds):
        seen, pending = set(seeds), list(seeds)
        while pending:
            for target in by_id[pending.pop()]['refs']:
                if target not in seen:
                    seen.add(target)
                    pending.append(target)
        return seen

    def parents(anchor, query, all_parents=False):
        kept, reasons = {anchor}, {anchor: {'anchor'}}
        covered = set(own[anchor])
        for parent in paths[anchor][1:]:
            why = set()
            if all_parents:
                why.add('whole_branch_ancestor')
            if (query & own[parent]) - covered:
                why.add('new_query_feature')
            if by_id[parent]['refs']:
                reached = set().union(*(own[j] for j in linked([parent])))
                if (query & reached) - covered:
                    why.add('reference_query_witness')
            if why:
                kept.add(parent)
                reasons[parent] = why
                covered.update(own[parent])
        return kept, reasons

    def group_for(anchor, query, witnesses):
        if whole_branch:
            # Complete the deepest explicitly routed section. Without an
            # explicit route, the retrieval anchor itself is the section.
            scope = next((i for i in paths[anchor] if i in witnesses), anchor)
            group = set(descendants[scope]) | set(paths[scope])
            reasons = {i: {'whole_matched_subtree'} for i in group}
        else:
            group, reasons = parents(anchor, query)
        for witness in witnesses:
            group.add(witness)
            reasons.setdefault(witness, set()).add('public_branch_witness')
        scanned = set()
        while group - scanned:
            current = min(group - scanned, key=order.get)
            scanned.add(current)
            for target in by_id[current]['refs']:
                extra, why = parents(target, query, whole_branch)
                group.update(extra)
                for node_id, values in why.items():
                    reasons.setdefault(node_id, set()).update(values)
                reasons.setdefault(target, set()).add('explicit_reference_from:' + current)
        return group, reasons

    proposals, rejected = [], []
    for d, demand in enumerate(demands):
        query = features(demand) & weights.keys()
        choices, exclusions = [], []
        for anchor in by_id:
            local = own[anchor] & query
            if not local:
                continue
            witnesses, conflicts = route(anchor, bindings[d])
            if conflicts:
                exclusions.append({'anchor': anchor, 'conflicting_branches': conflicts})
                continue
            group, reasons = group_for(anchor, query, witnesses)
            routing = set().union(*(own[i] for i in group))
            choices.append({'anchor': anchor, 'group': group, 'reasons': reasons,
                            'branch_witnesses': sorted(witnesses, key=order.get),
                            'branch_score': len(witnesses), 'route_score': score(query & routing),
                            'local_score': score(local), 'local_features': local})
        proposals.append(choices)
        rejected.append(exclusions)
    selected, trace, used = set(), [], 0
    taken, covered = [set() for _ in demands], [set() for _ in demands]
    while True:
        progressed = False
        for d, choices in enumerate(proposals):
            feasible = []
            for choice in choices:
                if choice['anchor'] in taken[d]:
                    continue
                novel = choice['local_features'] - covered[d]
                if require_novel and taken[d] and not novel:
                    continue
                added = choice['group'] - selected
                marginal = sum(costs[i] for i in added)
                if used + marginal > budget:
                    continue
                # Zero-new groups can record a shared demand once. They do
                # not spend tokens, and taken[] guarantees termination.
                rank = (-choice['branch_score'], -choice['route_score'],
                        -score(novel), marginal, order[choice['anchor']])
                feasible.append((rank, choice, added, marginal))
            if not feasible:
                continue
            _, choice, added, marginal = min(feasible, key=lambda item: item[0])
            selected.update(added)
            used += marginal
            taken[d].add(choice['anchor'])
            covered[d].update(choice['local_features'])
            progressed = True
            trace.append({'demand': d, 'anchor': choice['anchor'],
                          'group': sorted(choice['group'], key=order.get),
                          'added': sorted(added, key=order.get),
                          'reasons': {i: sorted(v) for i, v in choice['reasons'].items()},
                          'branch_witnesses': choice['branch_witnesses'],
                          'branch_score': choice['branch_score'],
                          'route_score': choice['route_score'], 'local_score': choice['local_score'],
                          'incremental_bytes': marginal, 'used_bytes': used})
        if not progressed:
            break
    ids = [node['id'] for node in nodes if node['id'] in selected]
    rendered = render_nodes(public, ids)
    if len(rendered.encode()) != used or used > budget:
        raise AssertionError('Raw branch evidence charge mismatch')
    return {'mode': mode, 'budget': budget, 'selected_ids': ids, 'rendered': rendered,
            'charged_bytes': used, 'trace': trace, 'demands': demands, 'shared_context': shared,
            'bindings': bindings, 'excluded_anchors': rejected,
            'branch_routing': use_binding, 'requires_novel_query_feature': require_novel,
            'explicit_references_followed': True, 'whole_matched_subtree': whole_branch,
            'demand_complete_claimed': False,
            'scope_limit': 'Observed one-token sibling-header contrasts are a heuristic; unrecognized scope remains ambiguous.'}
