"""Select complete, currently valid observation blocks without summarization.

Both selectors have identical candidates, query, lexical scores, byte budget,
catalog and access tools. Flat ranks all blocks. Tree routes through source-set
branches ranked by the mean of their best three block scores, then ranks blocks
inside each branch. This is a hierarchical selection policy, not a claim that
changing a Python container alone changes token costs.
"""
from collections import Counter, defaultdict
import copy
import hashlib
import math
import re

from experiments.concord_migration.transport import canonical
from experiments.concord_tree_native.projection import observation_parts

OLD_EVIDENCE_BYTES = 2400
GUIDE = (
    '\nSome older tool evidence is not loaded to limit context size. '
    'Visible excerpts are unchanged current evidence; [Not loaded from: ...] '
    'lists sources with omitted excerpts, not evidence of absence. '
    'Use the existing read_file or grep tools to retrieve needed details. '
    'The newest tool result is kept in full.'
)
STOP_WORDS = frozenset('a an the is are was were be been being to of in on at by '
    'for with from and or as this that these those it its what which who whom '
    'when where how did does do has have had'.split())


def terms(text):
    return [t for t in re.findall(r'\w+', text.casefold(), flags=re.UNICODE)
            if t not in STOP_WORDS]


def scores_for(candidates, question):
    documents = [Counter(terms(c['text'])) for c in candidates]
    query = set(terms(question))
    n = len(documents)
    df = Counter(t for doc in documents for t in doc)
    avg = sum(sum(d.values()) for d in documents) / n if n else 1
    result = []
    for doc in documents:
        length = sum(doc.values())
        score = 0.0
        for term in sorted(query):
            tf = doc[term]
            if tf:
                idf = math.log(1 + (n - df[term] + .5) / (df[term] + .5))
                score += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length / avg))
        result.append(score)
    return result


def candidate_blocks(stock, parts):
    tool_positions = [i for i, m in enumerate(stock) if m.get('role') == 'tool']
    newest = max(tool_positions, default=-1)
    candidates = []
    for i, entries in sorted(parts.items()):
        if ''.join(p['text'] for p in entries) != stock[i]['content']:
            raise ValueError('Official projection differs from current backing blocks')
        for j, part in enumerate(entries):
            scope = part['scope']
            if i == newest or scope is None or not part['text']:
                continue
            if not scope['sources'] or any(not s or not v for s, v in scope['sources']):
                raise ValueError('Candidate has missing source/version provenance')
            candidates.append({'position': (i, j), 'block_id': part['block_id'],
                'text': part['text'], 'bytes': len(part['text'].encode()),
                'scope': scope, 'branch': canonical(scope).decode()})
    return candidates, newest


def choose(candidates, question, method, budget):
    if method not in ('flat', 'tree') or type(budget) is not int or budget < 0:
        raise ValueError('Invalid selection method or evidence budget')
    scores = scores_for(candidates, question)
    def rank(k):
        c = candidates[k]
        return (-scores[k], -c['position'][0], c['position'][1])
    if method == 'flat':
        order = sorted(range(len(candidates)), key=rank)
    else:
        branches = defaultdict(list)
        for k, c in enumerate(candidates):
            branches[c['branch']].append(k)
        def branch_rank(item):
            key, indices = item
            top = sorted((scores[k] for k in indices), reverse=True)[:3]
            return (-sum(top) / len(top), -max(candidates[k]['position'][0] for k in indices), key)
        order = [k for _, indices in sorted(branches.items(), key=branch_rank)
                 for k in sorted(indices, key=rank)]
    kept, used = set(), 0
    for k in order:
        if used + candidates[k]['bytes'] <= budget:
            kept.add(candidates[k]['position'])
            used += candidates[k]['bytes']
    return kept, scores, order


def project(stock, parts, method, budget=OLD_EVIDENCE_BYTES):
    if method not in ('stock', 'flat', 'tree'):
        raise ValueError('Unknown projection arm')
    candidates, newest = candidate_blocks(stock, parts)
    questions = [m.get('content') for m in stock if m.get('role') == 'user']
    if not questions or any(not isinstance(q, str) for q in questions):
        raise ValueError('Expected explicit textual user query')
    question = '\n'.join(questions)
    available = {c['position'] for c in candidates}
    if method == 'stock':
        kept, scores, order = available, [], []
    else:
        kept, scores, order = choose(candidates, question, method, budget)
    omitted = available - kept
    result = copy.deepcopy(stock)
    catalogs = {}
    for i, entries in sorted(parts.items()):
        hidden = [p for j, p in enumerate(entries) if (i, j) in omitted]
        if not hidden:
            continue
        sources = sorted({s for p in hidden for s, _ in p['scope']['sources']})
        catalog = '[Not loaded from: ' + '; '.join(sources) + ']\n'
        catalogs[i] = catalog
        result[i]['content'] = ''.join(p['text'] for j, p in enumerate(entries)
                                     if (i, j) not in omitted) + '\n' + catalog
    if omitted:
        if result[0].get('role') != 'system' or not isinstance(result[0].get('content'), str):
            raise ValueError('Expected initial system instructions')
        result[0]['content'] += GUIDE
    # These checks protect raw evidence and tool protocol; they cannot prove
    # that removing evidence preserves model accuracy. Live evaluation does that.
    for i, original in enumerate(stock):
        if i not in catalogs and not (i == 0 and omitted):
            assert result[i] == original
        assert {k: v for k, v in result[i].items() if k != 'content'} == {
            k: v for k, v in original.items() if k != 'content'}
    stats = {'method': method, 'active': bool(omitted), 'budget_old_evidence_bytes': budget,
        'newest_tool_index': newest, 'candidate_blocks': len(candidates),
        'source_branches': len({c['branch'] for c in candidates}),
        'kept_positions': sorted(kept), 'omitted_positions': sorted(omitted),
        'old_available_bytes': sum(c['bytes'] for c in candidates),
        'old_kept_bytes': sum(c['bytes'] for c in candidates if c['position'] in kept),
        'catalog_bytes': sum(len(s.encode()) for s in catalogs.values()),
        'guide_bytes': len(GUIDE.encode()) if omitted else 0,
        'stock_bytes': len(canonical(stock)), 'projected_bytes': len(canonical(result)),
        'scores': scores, 'traversal_order': order}
    if method != 'stock':
        assert stats['old_kept_bytes'] <= budget
    return result, stats


class NativeProjection:
    def __init__(self, official, mode, record):
        self.official, self.mode, self.record = official, mode, record

    def __call__(self, messages, **kwargs):
        stock = self.official(messages, **kwargs)
        parts = observation_parts(stock, kwargs['runtime'], kwargs['tool_evidence'])
        sent, stats = project(stock, parts, self.mode)
        # Same-trajectory comparison isolates policy differences offline. It is
        # not substituted for the separate flat and tree model runs.
        flat, _ = project(stock, parts, 'flat')
        tree, _ = project(stock, parts, 'tree')
        self.record({'stock_messages': stock, 'sent_messages': sent,
            'observation_parts': parts, 'statistics': stats,
            'flat_tree_same': flat == tree,
            'stock_sha256': hashlib.sha256(canonical(stock)).hexdigest(),
            'sent_sha256': hashlib.sha256(canonical(sent)).hexdigest()})
        return sent
