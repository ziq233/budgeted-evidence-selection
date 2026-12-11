"""Budgeted raw-document selection with public structural evidence.

All arms see the same question, raw nodes, parent links and explicit references.
No evaluator, domain name, fixture id or precomputed relevance label is accepted.
Parent closure is conservative: it retains every ancestor, not a semantic claim
that every ancestor is necessary. Explicit non-parent references are deliberately
not followed in this version, so cross-source dependencies are a boundary test.
"""
from collections import Counter, defaultdict
import math
import re


MODES = ('full', 'flat_bm25', 'source_bundle', 'whole_source',
         'flat_path_rank', 'tree_path_closure', 'flat_path_closure')
STOP = frozenset('a an the is are was were be been being to of in on at for by with '
                 'and or as from this that these those it its what which how please '
                 'return report give using under according decimal integers integer '
                 'answer answers effective'.split())


def words(text):
    return [x for x in re.findall(r'\w+(?:\.\d+)?', text.casefold()) if x not in STOP]


def validate_public(public):
    if set(public) != {'question', 'nodes'} or not isinstance(public['question'], str):
        raise ValueError('Expected public question and nodes only')
    nodes = public['nodes']
    if not isinstance(nodes, list) or not nodes:
        raise ValueError('Nodes must be a nonempty list')
    by_id = {}
    for node in nodes:
        if set(node) != {'id', 'parent', 'source', 'text', 'refs'}:
            raise ValueError('Unsupported node contract')
        if any(not isinstance(node[k], str) or not node[k] for k in ('id', 'source', 'text')):
            raise ValueError('Empty node field')
        if node['id'] in by_id:
            raise ValueError('Duplicate node ID')
        if node['parent'] is not None and not isinstance(node['parent'], str):
            raise ValueError('Invalid parent')
        if not isinstance(node['refs'], list) or any(not isinstance(r, str) for r in node['refs']):
            raise ValueError('Invalid references')
        if len(set(node['refs'])) != len(node['refs']):
            raise ValueError('Repeated reference')
        by_id[node['id']] = node
    for node in nodes:
        if node['parent'] is not None:
            if node['parent'] not in by_id or by_id[node['parent']]['source'] != node['source']:
                raise ValueError('Missing or cross-source parent')
        if any(ref not in by_id or ref not in node['text'] for ref in node['refs']):
            raise ValueError('References must exist and be explicit in raw text')
        current, seen = node['id'], set()
        while current is not None:
            if current in seen:
                raise ValueError('Cyclic parent links')
            seen.add(current)
            current = by_id[current]['parent']
    return by_id


def render_nodes(public, ids):
    by_id = validate_public(public)
    ids = set(ids)
    if not ids <= set(by_id):
        raise ValueError('Cannot render unknown evidence')
    return ''.join(f"[id={n['id']} source={n['source']} parent={n['parent'] or '-'} "
                   f"refs={','.join(n['refs']) or '-'}]\n{n['text']}\n\n"
                   for n in public['nodes'] if n['id'] in ids)


def project(public, mode, budget):
    by_id = validate_public(public)
    if mode not in MODES or type(budget) is not int or budget < 0:
        raise ValueError('Unknown mode or invalid budget')
    nodes = public['nodes']
    order = {n['id']: i for i, n in enumerate(nodes)}
    token_counts = {n['id']: Counter(words(n['text'])) for n in nodes}
    query = set(words(public['question']))
    df = Counter(w for counts in token_counts.values() for w in counts)
    weights = {w: math.log(1 + (len(nodes) - count + .5) / (count + .5))
               for w, count in df.items()}
    avg = sum(sum(c.values()) for c in token_counts.values()) / len(nodes)
    costs = {n['id']: len(render_nodes(public, [n['id']]).encode()) for n in nodes}
    local = {}
    for node_id, counts in token_counts.items():
        length = sum(counts.values())
        local[node_id] = sum(weights[w] * counts[w] * 2.2 /
                             (counts[w] + 1.2 * (.25 + .75 * length / max(avg, 1)))
                             for w in query & counts.keys())
    source_ids = defaultdict(set)
    for n in nodes:
        source_ids[n['source']].add(n['id'])
    source_terms = {s: set().union(*(set(token_counts[i]) for i in ids))
                    for s, ids in source_ids.items()}

    def coverage(terms):
        return sum(weights[w] for w in query & set(terms))

    # Flat relational closure independently materializes the transitive
    # ancestor relation, without traversing a tree for a candidate.
    if mode == 'flat_path_closure':
        relation = {(i, i) for i in by_id}
        relation |= {(n['id'], n['parent']) for n in nodes if n['parent'] is not None}
        while True:
            expanded = relation | {(child, by_id[ancestor]['parent']) for child, ancestor in relation
                                   if by_id[ancestor]['parent'] is not None}
            if expanded == relation:
                break
            relation = expanded
        paths = {i: {a for child, a in relation if child == i} for i in by_id}
    else:
        paths = {}
        for node_id in by_id:
            path, current = set(), node_id
            while current is not None:
                path.add(current)
                current = by_id[current]['parent']
            paths[node_id] = path

    choices = []
    for node_id, node in by_id.items():
        own_terms = set(token_counts[node_id])
        path_terms = set().union(*(set(token_counts[i]) for i in paths[node_id]))
        if mode in ('tree_path_closure', 'flat_path_closure', 'flat_path_rank'):
            rank = (-coverage(path_terms), -local[node_id], order[node_id])
            group = paths[node_id] if mode != 'flat_path_rank' else {node_id}
            eligible = local[node_id] > 0
        elif mode == 'source_bundle':
            group = {node_id}
            remaining = (query & source_terms[node['source']]) - own_terms
            while remaining:
                possible = [i for i in source_ids[node['source']] - group if remaining & token_counts[i].keys()]
                if not possible:
                    raise AssertionError('Public source witness unavailable')
                chosen = min(possible, key=lambda i: (
                    -sum(weights[w] for w in remaining & token_counts[i].keys()) / costs[i], order[i]))
                group.add(chosen)
                remaining -= token_counts[chosen].keys()
            rank = (-coverage(source_terms[node['source']]), -local[node_id], order[node_id])
            eligible = local[node_id] > 0
        elif mode == 'whole_source':
            group = source_ids[node['source']]
            rank = (-coverage(source_terms[node['source']]), -local[node_id], order[node_id])
            eligible = local[node_id] > 0
        else:
            group = {node_id}
            rank = (-local[node_id], order[node_id])
            eligible = local[node_id] > 0
        if eligible:
            choices.append((rank, node_id, group))
    selected, trace, used = set(), [], 0
    if mode == 'full':
        selected = set(by_id)
        used = sum(costs.values())
    else:
        for rank, anchor, group in sorted(choices):
            added = group - selected
            incremental = sum(costs[i] for i in added)
            if added and used + incremental <= budget:
                selected.update(added)
                used += incremental
                trace.append({'anchor': anchor, 'added': sorted(added, key=order.get),
                              'incremental_bytes': incremental, 'used_bytes': used})
    ids = [n['id'] for n in nodes if n['id'] in selected]
    rendered = render_nodes(public, ids)
    if used != len(rendered.encode()) or (mode != 'full' and used > budget):
        raise AssertionError('Charged bytes differ from raw model evidence')
    return {'selected_ids': ids, 'rendered': rendered, 'charged_bytes': used,
            'budget': budget, 'mode': mode, 'trace': trace,
            'source_updates_tested': False, 'explicit_references_followed': False}
