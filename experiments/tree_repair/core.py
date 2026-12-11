from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import copy
import hashlib
import json


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class Interval:
    id: str
    start: int
    end: int


@dataclass
class Branch:
    item: Interval
    low: int
    high: int
    left: object = None
    right: object = None


class SourceTree:
    """Source -> balanced range tree. Exact overlap, no semantic inference.

    Both flat and tree start from the same source-key hash lookup. Counters
    include internal-node visits. Build/update work is separate from queries.
    Ranges are zero-based, half-open in the PRE-EDIT source version.
    """
    def __init__(self, entries):
        self.entries = {p: sorted(rows, key=lambda x: (x.start, x.end, x.id)) for p, rows in entries.items()}
        self.roots = {}
        self.build_nodes = 0
        for path, rows in self.entries.items():
            if any(x.start < 0 or x.end <= x.start for x in rows):
                raise ValueError('Invalid observed range')
            if len({x.id for x in rows}) != len(rows):
                raise ValueError('Duplicate observation id')
            self.roots[path] = self._build(rows)

    def _build(self, rows):
        if not rows:
            return None
        middle = len(rows) // 2
        item = rows[middle]
        left, right = self._build(rows[:middle]), self._build(rows[middle+1:])
        self.build_nodes += 1
        return Branch(item, min([item.start] + [n.low for n in (left, right) if n]),
                      max([item.end] + [n.high for n in (left, right) if n]), left, right)

    def query(self, path, start, end, method='tree', coordinate_shift=False):
        if path not in self.entries:
            raise KeyError(path)
        if type(start) is not int or type(end) is not int or start < 0 or end < start:
            raise ValueError('Invalid change range')
        # Insertion/deletion shifts later coordinates: conservatively include the
        # suffix. This is explicit invalidation, not guessed span relocation.
        def overlaps(low, high):
            if coordinate_shift or start == end:
                return high > start
            return low < end and high > start
        result, count = [], 0
        if method == 'flat':
            for row in self.entries[path]:
                count += 1
                if overlaps(row.start, row.end):
                    result.append(row.id)
        elif method == 'tree':
            def visit(node):
                nonlocal count
                if node is None:
                    return
                count += 1
                if not overlaps(node.low, node.high):
                    return
                if overlaps(node.item.start, node.item.end):
                    result.append(node.item.id)
                visit(node.left)
                visit(node.right)
            visit(self.roots[path])
        else:
            raise ValueError('Unknown indexing method')
        return sorted(result), count


class Context:
    """Dependency edges come from consumed inputs, never model-written citations.

    The task scheduler specifies explicit transformation inputs. Thus these are
    conservative execution dependencies, not automatically discovered semantic
    dependencies in arbitrary conversation history.
    """
    def __init__(self, sources, specs):
        self.sources = dict(sources)
        self.versions = {key: digest(value) for key, value in sources.items()}
        self.specs = {s['id']: copy.deepcopy(s) for s in specs}
        if len(self.specs) != len(specs) or set(self.specs) & set(sources):
            raise ValueError('Duplicate node id')
        known = set(sources)
        for spec in specs:
            if not spec['inputs'] or any(i not in known for i in spec['inputs']):
                raise ValueError('Inputs must form an explicit acyclic topological workflow')
            known.add(spec['id'])
        self.records = {}
        self.reverse = defaultdict(set)
        self.read_trace = []

    def clone(self):
        return copy.deepcopy(self)

    def input(self, key):
        if key in self.sources:
            return {'id': key, 'version': self.versions[key], 'text': self.sources[key]}
        record = self.records[key]
        if record['stale']:
            raise ValueError('Cannot consume stale derived input: ' + key)
        return {'id': key, 'version': record['version'], 'text': record['text']}

    def compute(self, node, generate):
        spec = self.specs[node]
        inputs = []
        for key in spec['inputs']:
            observation = self.input(key)
            inputs.append(observation)
            self.read_trace.append({'consumer': node, 'input': key, 'version': observation['version']})
        text = generate(spec, inputs)
        if type(text) is not str or not text.strip():
            raise ValueError('Empty derived content')
        dependencies = {x['id']: x['version'] for x in inputs}
        version = digest(json.dumps({'text': text, 'dependencies': dependencies}, sort_keys=True))
        if node in self.records:
            for old in self.records[node]['dependencies']:
                self.reverse[old].discard(node)
        for parent in dependencies:
            self.reverse[parent].add(node)
        self.records[node] = {'text': text, 'version': version, 'dependencies': dependencies, 'stale': False}

    def prepare(self, generate):
        for node in self.specs:
            self.compute(node, generate)

    def update(self, after, expected_versions, method='tree', propagate=True):
        if set(after) != set(self.sources) or expected_versions != self.versions:
            raise ValueError('Source identity/version mismatch; no guessed repair')
        changed = sorted(key for key in after if after[key] != self.sources[key])
        entries = {key: [Interval(key, 0, max(1, len(text.splitlines())))]
                   for key, text in self.sources.items()}
        tree = SourceTree(entries)
        selected, query_visits = [], 0
        for key in changed:
            # Live pilot records whole-source observations. The separate range
            # benchmark tests many observations within a source.
            f, _ = tree.query(key, 0, len(self.sources[key].splitlines()), 'flat', True)
            t, _ = tree.query(key, 0, len(self.sources[key].splitlines()), 'tree', True)
            if f != t:
                raise AssertionError('Flat/tree affected observation mismatch')
            ids, count = tree.query(key, 0, len(self.sources[key].splitlines()), method, True)
            selected.extend(ids)
            query_visits += count
        affected, queue = set(), deque(selected)
        edge_visits = 0
        while queue:
            parent = queue.popleft()
            for child in sorted(self.reverse[parent]):
                edge_visits += 1
                if child not in affected:
                    affected.add(child)
                    queue.append(child)
        self.sources = dict(after)
        self.versions = {key: digest(value) for key, value in after.items()}
        if propagate:
            for key in affected:
                self.records[key]['stale'] = True
        return {'changed_sources': changed, 'affected_derived': sorted(affected),
                'query_node_visits': query_visits, 'tree_build_nodes': tree.build_nodes,
                'dependency_edges_visited': edge_visits}

    def demand(self, node, generate, repaired):
        if node in self.sources:
            return
        if not self.records[node]['stale']:
            return
        for parent in self.specs[node]['inputs']:
            self.demand(parent, generate, repaired)
        self.compute(node, generate)
        repaired.append(node)

    def repair(self, policy, target, generate):
        repaired = []
        if policy == 'observations_only':
            return repaired
        if policy == 'rebuild_all':
            for node in self.specs:
                self.records[node]['stale'] = True
        if policy in ('rebuild_all', 'dependency_eager'):
            for node in self.specs:
                self.demand(node, generate, repaired)
        elif policy == 'dependency_lazy':
            self.demand(target, generate, repaired)
        else:
            raise ValueError('Unknown repair policy')
        return repaired

    def closure(self, target):
        nodes = set()
        def walk(key):
            if key in nodes:
                return
            nodes.add(key)
            if key in self.specs:
                for parent in self.specs[key]['inputs']:
                    walk(parent)
        walk(target)
        return nodes

    def stale_by_versions(self):
        stale = set()
        for key in self.specs:
            record = self.records[key]
            for parent, version in record['dependencies'].items():
                actual = self.versions[parent] if parent in self.sources else self.records[parent]['version']
                if actual != version or parent in stale:
                    stale.add(key)
                    break
        return stale

    def final_evidence(self, target):
        selected = self.closure(target)
        # Every method sees the same current raw source scope, including the
        # observation-only baseline. No stale-only straw-man baseline.
        return {'current_sources': [self.input(k) for k in sorted(selected & self.sources.keys())],
                'derived_notes': [{'id': k, 'text': self.records[k]['text']}
                                  for k in self.specs if k in selected]}
