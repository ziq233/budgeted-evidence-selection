"""Source/version-scoped shared binary evidence trees; no semantic pruning.

The official Concord projection runs first. Only valid mutable observation
payloads can share exact byte strings. System/user/assistant turns, tool calls,
non-managed tool results and refresh notices keep their original positions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import copy
import hashlib
import json
import re

MARKER = re.compile(r'\[\[(E|/E|R):([0-9a-f]{1,12})\]\]')
GUIDE = ('\nEvidence sharing: [[E:id]]text[[/E:id]] defines literal text; '
         '[[R:id]] repeats that exact text at this position, from the same source version.')
MIN_BYTES = 160


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


@dataclass
class Node:
    key: str
    text: str
    children: tuple = ()
    identity: str = ''


def make_tree(text, scope):
    # Zero-width boundaries retain every byte, including whitespace. Generic
    # punctuation also separates presentation prefixes from repeated sentences;
    # it does not interpret file formats, entities, questions or source facts.
    chunks = [x for x in re.split(r'(?<=[.!?;。！？；])(?=\s)|(?<=\n)', text) if x]
    if not chunks:
        raise ValueError('An eligible observation must be nonempty')
    def make(parts):
        content = ''.join(parts)
        identity = hashlib.sha256(canonical(scope)+b'\0'+content.encode()).hexdigest()
        key = identity[:12]
        if len(parts) == 1:
            return Node(key, content, identity=identity)
        mid = len(parts)//2
        return Node(key, content, (make(parts[:mid]), make(parts[mid:])), identity=identity)
    return make(chunks)


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


def shared_plans(roots, method):
    """Two equivalent selection implementations: recursive tree and flat spans.

    Both use the same byte chunk boundaries, first occurrence ownership and
    largest repeated subtree preference. This isolates representation from
    selection semantics; equivalence is not an independent model replicate.
    """
    counts = Counter(n.key for root in roots for n in walk(root))
    seen, definitions, identities = set(), {}, {}
    for root in roots:
        for node in walk(root):
            if node.key in definitions and (definitions[node.key] != node.text or identities[node.key] != node.identity):
                raise ValueError('Evidence id collision')
            definitions[node.key] = node.text
            identities[node.key] = node.identity
    def decision(node):
        if len(node.text.encode()) < MIN_BYTES or counts[node.key] < 2:
            return None
        if node.key in seen:
            return ('ref', node.key)
        seen.add(node.key)
        return ('define', node.key)
    def tree(node):
        selected = decision(node)
        if selected is not None:
            return [selected]
        if not node.children:
            return [('text', node.text)]
        return [piece for child in node.children for piece in tree(child)]
    def flat(root):
        # Flat interval directory with subtree-end offsets, no query recursion.
        entries = []
        stack = [(root, False, None)]
        while stack:
            node, closing, index = stack.pop()
            if closing:
                entries[index][1] = len(entries)
                continue
            index = len(entries); entries.append([node, None])
            stack.append((node, True, index))
            for child in reversed(node.children):
                stack.append((child, False, None))
        result, cursor = [], 0
        while cursor < len(entries):
            node, end = entries[cursor]
            selected = decision(node)
            if selected is not None:
                result.append(selected); cursor = end
            elif not node.children:
                result.append(('text', node.text)); cursor += 1
            else:
                cursor += 1
        return result
    if method not in ('tree', 'flat'):
        raise ValueError('Unknown evidence selection method')
    plans = [(tree if method == 'tree' else flat)(root) for root in roots]
    used = Counter(value for plan in plans for kind,value in plan if kind == 'ref')
    # A later larger subtree may hide a potential repeat counted in the forest.
    # Remove unreferenced definitions; their original bytes remain verbatim.
    plans = [[('text', definitions[value]) if kind == 'define' and not used[value]
              else (kind,value) for kind,value in plan] for plan in plans]
    return plans, {key: definitions[key] for key in used}


def encode(plan, definitions):
    out = []
    for kind, value in plan:
        if kind == 'text': out.append(value)
        elif kind == 'define': out.append(f'[[E:{value}]]'+definitions[value]+f'[[/E:{value}]]')
        elif kind == 'ref': out.append(f'[[R:{value}]]')
        else: raise ValueError('Unknown plan element')
    return ''.join(out)


def decode_texts(texts):
    """Decode only model-visible definitions/references, with no source access."""
    definitions, restored = {}, []
    for text in texts:
        out, cursor = [], 0
        while (match := MARKER.search(text, cursor)) is not None:
            out.append(text[cursor:match.start()])
            token = match.group(); _, key = match.groups()
            if token.startswith('[[E:'):
                close = f'[[/E:{key}]]'
                end = text.index(close, match.end())
                literal = text[match.end():end]
                if MARKER.search(literal) or key in definitions:
                    raise ValueError('Nested or duplicate definition')
                definitions[key] = literal; out.append(literal)
                cursor = end+len(close)
            elif token.startswith('[[R:'):
                if key not in definitions:
                    raise ValueError('Forward or missing evidence definition')
                out.append(definitions[key]); cursor = match.end()
            else:
                raise ValueError('Unmatched evidence closing marker')
        out.append(text[cursor:]); restored.append(''.join(out))
    return restored


def project(stock_messages, observations, method='tree'):
    """observations: per-message ordered parts, with scope or None per part.

    Scope contains source identities, current versions and transform type.
    Nothing reads task questions, gold answers, document titles or task IDs.
    """
    for message in stock_messages:
        content = message.get('content')
        if isinstance(content, str) and MARKER.search(content):
            raise ValueError('Reserved evidence marker appears in original content')
    roots, positions = [], []
    for index, parts in observations.items():
        if ''.join(p['text'] for p in parts) != stock_messages[index]['content']:
            raise ValueError('Official observation projection does not match its blocks')
        for offset, part in enumerate(parts):
            if part['scope'] is not None:
                roots.append(make_tree(part['text'], part['scope']))
                positions.append((index, offset))
    plans, definitions = shared_plans(roots, method)
    # Full provenance-aware hashes stay in the local tree. Short labels are
    # scoped to this complete prompt and reduce model-facing reference overhead.
    labels = {}
    for plan in plans:
        for kind, key in plan:
            if kind == 'define' and key not in labels:
                labels[key] = str(len(labels)+1)
    wire_definitions = {labels[key]: text for key,text in definitions.items()}
    wire_plans = [[(kind, value if kind == 'text' else labels[value]) for kind,value in plan] for plan in plans]
    changed = copy.deepcopy(observations)
    for (index, offset), plan in zip(positions, wire_plans):
        changed[index][offset]['text'] = encode(plan, wire_definitions)
    result = copy.deepcopy(stock_messages)
    for index, parts in changed.items():
        result[index]['content'] = ''.join(p['text'] for p in parts)
    decoded = decode_texts([m.get('content') or '' for m in result])
    if decoded != [m.get('content') or '' for m in stock_messages]:
        raise AssertionError('Byte-exact transcript reconstruction failed')
    before_bytes = len(canonical(stock_messages))
    if definitions:
        if result[0]['role'] != 'system' or not isinstance(result[0]['content'], str):
            raise ValueError('Expected official first system message')
        result[0]['content'] += GUIDE
    # Fixed cost rule, not recovery from failure: no share if representation
    # overhead exceeds savings. The official representation is an allowed cut.
    active = len(canonical(result)) < before_bytes
    if not active:
        result = copy.deepcopy(stock_messages)
    return result, {'active': active, 'stock_bytes': before_bytes,
        'projected_bytes': len(canonical(result)), 'eligible_observations': len(roots),
        'tree_nodes': sum(1 for root in roots for _ in walk(root)),
        'shared_definitions': len(definitions) if active else 0,
        'references': sum(k == 'ref' for p in plans for k,_ in p) if active else 0,
        'exact_reconstruction': True, 'method': method}


def observation_parts(messages, runtime, tool_evidence):
    parts = {}
    for index, message in enumerate(messages):
        if message.get('role') != 'tool': continue
        block_ids = tool_evidence.get(str(message.get('tool_call_id')), ())
        if not block_ids: continue
        current = []
        for block_id in block_ids:
            block = runtime.get_block(block_id)
            if block.is_mutable_block() and not block.is_valid(): continue
            scope = None
            if block.is_mutable_block() and block.is_valid() and block.source_set:
                scope = {'transform': str(block.transform_type),
                    'sources': sorted((s.object_id, s.version) for s in block.source_set)}
            current.append({'text': block.content, 'scope': scope, 'block_id': block_id})
        parts[index] = current
    return parts


class NativeProjection:
    """A single replacement of the official loop's existing projection hook."""
    def __init__(self, official, mode, record):
        if mode not in ('stock', 'tree'): raise ValueError('Unknown live mode')
        self.official, self.mode, self.record = official, mode, record
        self.last_stock = None

    def __call__(self, messages, **kwargs):
        stock = self.official(messages, **kwargs)
        parts = observation_parts(stock, kwargs['runtime'], kwargs['tool_evidence'])
        tree, stats = project(stock, parts, 'tree')
        flat, flat_stats = project(stock, parts, 'flat')
        if tree != flat:
            raise AssertionError('Flat/tree evidence selection differs')
        sent = stock if self.mode == 'stock' else tree
        self.last_stock = stock
        self.record({'stock_messages': stock, 'sent_messages': sent,
                     'observation_parts': parts, 'statistics': stats,
                     'flat_same_projection': True,
                     'stock_sha256': hashlib.sha256(canonical(stock)).hexdigest(),
                     'sent_sha256': hashlib.sha256(canonical(sent)).hexdigest()})
        return sent
