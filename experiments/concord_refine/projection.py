"""Compare finer evidence units, source coverage, and exact duplicate reuse.

No corpus access, answer labels, generated summaries or extra model calls.
All operations follow the official current-version projection.
"""
import copy
import hashlib
from collections import defaultdict

from experiments.concord_demand import projection as old
from experiments.concord_holdout.projection import formatted, FORMAT
from experiments.concord_tree_native.projection import observation_parts
from experiments.concord_migration.transport import canonical

MODES = ('stock', 'flat', 'tree', 'span_flat', 'span_tree', 'dedup')
UNIT_BYTES = 480
BUDGET = 2400
SPAN_GUIDE = ('\nOlder tool results may contain unchanged excerpts. [Omitted] marks '
    'a gap, not evidence of absence. Sources identify the current evidence; '
    'use the existing read_file or grep tools if more context is needed. '
    'The newest tool result is retained in full.')
DEDUP_GUIDE = ('\n[Same evidence at tool ID, chars A:B] refers to the identical '
    'text at zero-based character offsets A through B (exclusive) in that '
    'later tool result. The source and version are identical.')


def split_spans(text):
    """Contiguous groups of complete lines; never split a sentence mid-line."""
    spans, start, end, used = [], 0, 0, 0
    for line in text.splitlines(keepends=True):
        size = len(line.encode())
        if used and used + size > UNIT_BYTES:
            spans.append((start, end)); start = end; used = 0
        used += size; end += len(line)
    if end > start:
        spans.append((start, end))
    assert ''.join(text[a:b] for a, b in spans) == text
    return spans


def span_project(stock, parts, mode, budget=BUDGET):
    if mode not in ('span_flat', 'span_tree'):
        raise ValueError('Unknown span policy')
    blocks, newest = old.candidate_blocks(stock, parts)
    units = []
    for block in blocks:
        for k, (a, b) in enumerate(split_spans(block['text'])):
            text = block['text'][a:b]
            units.append({**block, 'parent': block['position'],
                'position': (*block['position'], k), 'span': (a, b),
                'text': text, 'bytes': len(text.encode())})
    question = '\n'.join(m['content'] for m in stock if m['role'] == 'user')
    scores = old.scores_for(units, question)
    def rank(k):
        return (-scores[k], -units[k]['position'][0], units[k]['position'][1:])
    if mode == 'span_flat':
        order = sorted(range(len(units)), key=rank)
    else:
        branches = defaultdict(list)
        for k, u in enumerate(units):
            branches[u['branch']].append(k)
        def branch_rank(key):
            indices = branches[key]
            top = sorted((scores[k] for k in indices), reverse=True)[:3]
            return (-sum(top)/len(top), -max(units[k]['position'][0] for k in indices), key)
        queues = [sorted(branches[key], key=rank) for key in sorted(branches, key=branch_rank)]
        # Source -> block -> contiguous passage hierarchy. Breadth at each
        # depth protects source coverage; flat uses exactly the same leaf units.
        order = [queue[depth] for depth in range(max(map(len, queues), default=0))
                 for queue in queues if depth < len(queue)]
    chosen, used = set(), 0
    for k in order:
        if used + units[k]['bytes'] <= budget:
            chosen.add(k); used += units[k]['bytes']
    selected = defaultdict(list)
    for k in sorted(chosen):
        selected[units[k]['parent']].append(units[k]['span'])
    candidates = {b['position']: b for b in blocks}
    result = copy.deepcopy(stock); changed = 0
    for i, entries in parts.items():
        rendered = []
        for j, p in enumerate(entries):
            key = (i, j)
            if key not in candidates:
                rendered.append(p['text']); continue
            spans = selected[key]
            if sum(b-a for a, b in spans) == len(p['text']):
                rendered.append(p['text']); continue
            changed += 1
            sources = '; '.join(s for s, _ in p['scope']['sources'])
            chunks, cursor = [], 0
            for a, b in spans:
                if a != cursor:
                    chunks.append('\n[Omitted]\n')
                chunks.append(p['text'][a:b]); cursor = b
            if cursor != len(p['text']):
                chunks.append('\n[Omitted]\n')
            rendered.append('[Excerpts from: '+sources+']\n'+''.join(chunks)+'\n')
        result[i]['content'] = ''.join(rendered)
    if changed:
        result[0]['content'] += SPAN_GUIDE
    assert used <= budget
    return result, {'method': mode, 'active': bool(changed), 'newest_tool_index': newest,
        'candidate_blocks': len(blocks), 'units': len(units), 'changed_blocks': changed,
        'old_available_bytes': sum(b['bytes'] for b in blocks), 'old_kept_bytes': used,
        'selected_spans': [{'position': list(key), 'spans': value} for key, value in selected.items()],
        'kept_source_branches': len({units[k]['branch'] for k in chosen}),
        'stock_bytes': len(canonical(stock)), 'projected_bytes': len(canonical(result))}


def dedup_project(stock, parts):
    old.candidate_blocks(stock, parts)  # Validate official projection provenance.
    result = copy.deepcopy(stock)
    all_parts = [(i, j, p) for i, entries in sorted(parts.items())
                 for j, p in enumerate(entries) if p['scope'] is not None and p['text']]
    replacements, kept = {}, []
    for i, j, p in reversed(all_parts):
        replacement = None
        for ti, tj, target in kept:
            if ti <= i or target['scope'] != p['scope']:
                continue
            a = target['text'].find(p['text'])
            if a < 0:
                continue
            b = a + len(p['text'])
            marker = '[Same evidence at tool '+stock[ti]['tool_call_id']+f', chars {a}:{b}]\n'
            if len(marker.encode()) >= len(p['text'].encode()):
                continue
            replacement = {'position': (i, j), 'target': (ti, tj), 'span': (a, b), 'marker': marker}
            break
        if replacement:
            replacements[i, j] = replacement
        else:
            kept.append((i, j, p))
    # Resolve references backwards so offsets refer to the *sent* later tool
    # result, including any shortened earlier blocks in that result.
    for i, entries in sorted(parts.items(), reverse=True):
        for j, _ in enumerate(entries):
            if (i, j) not in replacements:
                continue
            r = replacements[i, j]; ti, tj = r['target']; a, b = r['span']
            prefix = sum(len(replacements[ti, q]['marker'] if (ti, q) in replacements else parts[ti][q]['text']) for q in range(tj))
            r['sent_span'] = (prefix+a, prefix+b)
            r['marker'] = '[Same evidence at tool '+stock[ti]['tool_call_id']+f', chars {prefix+a}:{prefix+b}]\n'
        result[i]['content'] = ''.join(replacements[i, j]['marker'] if (i, j) in replacements
                                     else p['text'] for j, p in enumerate(entries))
    if replacements:
        result[0]['content'] += DEDUP_GUIDE
    # Fixed encoding-cost decision, not exception recovery. A reference is only
    # emitted if its complete serialized representation is shorter.
    if len(canonical(result)) >= len(canonical(stock)):
        result = copy.deepcopy(stock); replacements = {}
    for (i, j), r in replacements.items():
        ti, tj = r['target']; a, b = r['span']
        assert (ti, tj) not in replacements
        assert parts[ti][tj]['text'][a:b] == parts[i][j]['text']
        assert parts[ti][tj]['scope'] == parts[i][j]['scope']
        sa, sb = r['sent_span']
        assert result[ti]['content'][sa:sb] == parts[i][j]['text']
    return result, {'method': 'dedup', 'active': bool(replacements),
        'references': list(replacements.values()), 'exact_reconstruction': True,
        'stock_bytes': len(canonical(stock)), 'projected_bytes': len(canonical(result))}


def project(stock, parts, mode):
    if mode in ('stock', 'flat', 'tree'):
        sent, stats = old.project(stock, parts, mode)
    elif mode in ('span_flat', 'span_tree'):
        sent, stats = span_project(stock, parts, mode)
    elif mode == 'dedup':
        sent, stats = dedup_project(stock, parts)
    else:
        raise ValueError('Unknown refinement policy')
    newest = max((i for i, m in enumerate(stock) if m['role'] == 'tool'), default=-1)
    for i, m in enumerate(stock):
        assert {k: v for k, v in m.items() if k != 'content'} == {k: v for k, v in sent[i].items() if k != 'content'}
        if i == newest or (i not in parts and i != 0):
            assert sent[i] == m
    return sent, stats


class NativeProjection:
    def __init__(self, official, mode, record):
        if mode not in MODES:
            raise ValueError('Unknown mode')
        self.official, self.mode, self.record = official, mode, record

    def __call__(self, messages, **kwargs):
        original = self.official(messages, **kwargs)
        stock = formatted(original)
        parts = observation_parts(stock, kwargs['runtime'], kwargs['tool_evidence'])
        sent, stats = project(stock, parts, self.mode)
        flat, _ = project(stock, parts, 'span_flat')
        tree, _ = project(stock, parts, 'span_tree')
        self.record({'official_messages': original, 'stock_messages': stock,
            'sent_messages': sent, 'observation_parts': parts, 'statistics': stats,
            'span_flat_tree_same': flat == tree, 'format_contract': FORMAT,
            'stock_sha256': hashlib.sha256(canonical(stock)).hexdigest(),
            'sent_sha256': hashlib.sha256(canonical(sent)).hexdigest()})
        return sent
