"""Snapshot-consistent partition views and result-sensitive derived dependencies.

Operators are trusted pure functions. The engine observes no task labels and
does not infer semantic dependencies. Prefix scopes are explicit contracts, and
all partitions in a scope (including nonmatches) are dependencies. A reducer
receives every non-None fragment in canonical key order, including an empty map.

Snapshot acquisition is the backend's responsibility. This implementation diffs
complete immutable snapshots; it does NOT eliminate domain discovery scans or
promise that the acquired revision remains the latest during evaluation. Local
evaluation savings are not model-token savings. Errors are latched and never
cause a fallback to stale output or another maintenance policy.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
import time
from types import MappingProxyType
from typing import Callable


def _path(value, *, prefix=False):
    if not isinstance(value, str):
        raise TypeError('Resource paths must be strings')
    if prefix and value == '':
        return
    if not value or '\\' in value or '\x00' in value or any(
            part in ('', '.', '..') for part in value.split('/')):
        raise ValueError('Expected a canonical slash-separated resource path')


def _identifier(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Node identifier must be a nonempty string')


def _within(key, prefix):
    return not prefix or key == prefix or key.startswith(prefix + '/')


@dataclass(frozen=True)
class Snapshot:
    revision: int
    records: Mapping[str, str]

    def __post_init__(self):
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError('Snapshot revision must be a nonnegative integer')
        if not isinstance(self.records, Mapping):
            raise TypeError('Snapshot records must be a mapping')
        records = dict(self.records)
        for key, value in records.items():
            _path(key)
            if not isinstance(value, str):
                raise TypeError('Snapshot record values must be strings')
        object.__setattr__(self, 'records', MappingProxyType(records))


@dataclass(frozen=True)
class PartitionQuery:
    query_id: str
    prefix: str
    evaluator: Callable[[str, str], str | None]
    reducer: Callable[[Mapping[str, str]], str]
    membership_only: bool = False

    def __post_init__(self):
        _identifier(self.query_id)
        _path(self.prefix, prefix=True)
        if not callable(self.evaluator) or not callable(self.reducer):
            raise TypeError('Query evaluator and reducer must be callable')
        if type(self.membership_only) is not bool:
            raise TypeError('membership_only must be boolean')


@dataclass(frozen=True)
class QueryState:
    node_id: str
    content: str
    result_revision: int
    source_checkpoint: int
    dirty: bool = False
    inputs: tuple[str, ...] = ()
    input_revisions: tuple[int, ...] = ()


class _PrefixIndex:
    def __init__(self):
        self.root = {'queries': set(), 'children': {}}

    def add(self, prefix, node_id):
        node = self.root
        for part in prefix.split('/') if prefix else ():
            node = node['children'].setdefault(part, {'queries': set(), 'children': {}})
        node['queries'].add(node_id)

    def match(self, key, counters):
        node = self.root
        result = set(node['queries'])
        counters['dispatch_trie_steps'] += 1
        for part in key.split('/'):
            counters['dispatch_trie_steps'] += 1
            node = node['children'].get(part)
            if node is None:
                break
            result.update(node['queries'])
        counters['dispatch_scope_checks'] += len(result)
        return result


class Engine:
    """Maintain query views; lazily ensure explicit deterministic derived nodes.

    full: evaluate every partition of every query at each refresh.
    affected_full: dispatch changes, then reevaluate entire affected queries.
    incremental: dispatch changes and only reevaluate changed partitions.
    flat/tree dispatchers have identical scope semantics and model-visible output.
    """
    def __init__(self, backend, mode='incremental', dispatcher='tree'):
        if mode not in ('full', 'affected_full', 'incremental'):
            raise ValueError('Unknown maintenance mode')
        if dispatcher not in ('flat', 'tree'):
            raise ValueError('Unknown scope dispatcher')
        self.backend, self.mode, self.dispatcher = backend, mode, dispatcher
        self.counters = Counter()
        self._failure = None
        self._states = {}
        self._queries = {}
        self._fragments = {}
        self._derived = {}
        self._children = {}
        self._index = _PrefixIndex()
        self._snapshot = self._take_snapshot()

    def _guard(self):
        if self._failure is not None:
            raise RuntimeError('Query engine is failed; create a new engine after resolving the error') from self._failure

    def _take_snapshot(self):
        started = time.perf_counter()
        self.counters['snapshot_calls'] += 1
        try:
            snapshot = self.backend.snapshot()
            if not isinstance(snapshot, Snapshot):
                raise TypeError('Backend must return an immutable Snapshot')
            self.counters['snapshot_records'] += len(snapshot.records)
            return snapshot
        finally:
            self.counters['snapshot_seconds'] += time.perf_counter() - started

    def _evaluate(self, query, key, value):
        self.counters['part_evaluations'] += 1
        fragment = query.evaluator(key, '' if query.membership_only else value)
        if fragment is not None and not isinstance(fragment, str):
            raise TypeError('Partition evaluator must return str or None')
        return fragment

    def _reduce(self, reducer, values):
        self.counters['reductions'] += 1
        result = reducer(values)
        if not isinstance(result, str):
            raise TypeError('View reducer must return str')
        return result

    def _all_fragments(self, query, snapshot):
        fragments = {}
        for key, value in sorted(snapshot.records.items()):
            self.counters['partition_membership_checks'] += 1
            if _within(key, query.prefix):
                fragment = self._evaluate(query, key, value)
                if fragment is not None:
                    fragments[key] = fragment
        return fragments

    def _query_content(self, query, fragments):
        return self._reduce(query.reducer, MappingProxyType(dict(sorted(fragments.items()))))

    def register_query(self, query):
        self._guard()
        if not isinstance(query, PartitionQuery):
            raise TypeError('Expected PartitionQuery')
        if query.query_id in self._states:
            raise ValueError('Duplicate node identifier')
        try:
            fragments = self._all_fragments(query, self._snapshot)
            content = self._query_content(query, fragments)
        except Exception as exc:
            self._failure = exc
            raise
        state = QueryState(query.query_id, content, 1, self._snapshot.revision)
        self._queries[query.query_id] = query
        self._fragments[query.query_id] = fragments
        self._states[query.query_id] = state
        self._index.add(query.prefix, query.query_id)
        return state

    def _stage_ensure(self, node_id, states, visiting):
        if node_id not in states:
            raise KeyError(node_id)
        if node_id not in self._derived:
            return states[node_id]
        if node_id in visiting:
            raise ValueError('Derived dependency cycle')
        visiting.add(node_id)
        inputs, reducer = self._derived[node_id]
        parents = [self._stage_ensure(parent, states, visiting) for parent in inputs]
        visiting.remove(node_id)
        old = states[node_id]
        revisions = tuple(parent.result_revision for parent in parents)
        content = old.content
        if revisions != old.input_revisions:
            content = self._reduce(reducer, tuple(parent.content for parent in parents))
        state = replace(old, content=content,
            result_revision=old.result_revision + int(content != old.content),
            source_checkpoint=self._snapshot.revision, dirty=False, input_revisions=revisions)
        states[node_id] = state
        return state

    def register_derived(self, node_id, inputs, reducer):
        self._guard()
        _identifier(node_id)
        if node_id in self._states:
            raise ValueError('Duplicate node identifier')
        if not isinstance(inputs, tuple) or not inputs:
            raise ValueError('Derived inputs must be a nonempty tuple of existing node identifiers')
        if not callable(reducer):
            raise TypeError('Derived reducer must be callable')
        for parent in inputs:
            if parent not in self._states:
                raise KeyError(parent)
        states = dict(self._states)
        try:
            parents = [self._stage_ensure(parent, states, set()) for parent in inputs]
            content = self._reduce(reducer, tuple(parent.content for parent in parents))
        except Exception as exc:
            self._failure = exc
            raise
        state = QueryState(node_id, content, 1, self._snapshot.revision, False,
                           inputs, tuple(parent.result_revision for parent in parents))
        self.counters['changed_outputs'] += sum(
            states[key].content != self._states[key].content for key in self._states)
        states[node_id] = state
        self._states = states
        self._derived[node_id] = (inputs, reducer)
        for parent in inputs:
            self._children.setdefault(parent, set()).add(node_id)
        return state

    def read(self, node_id):
        """Return published state, including dirty=True for unchecked descendants."""
        self._guard()
        return self._states[node_id]

    @property
    def snapshot(self):
        """The immutable snapshot used by the currently published query states."""
        self._guard()
        return self._snapshot

    def ensure(self, node_id):
        self._guard()
        if node_id not in self._states:
            raise KeyError(node_id)
        started = time.perf_counter()
        states = dict(self._states)
        try:
            result = self._stage_ensure(node_id, states, set())
        except Exception as exc:
            self._failure = exc
            raise
        finally:
            self.counters['elapsed_seconds'] += time.perf_counter() - started
        self.counters['changed_outputs'] += sum(
            states[key].content != self._states[key].content for key in self._states)
        self._states = states
        return result

    def _dispatch(self, changed, old, new):
        affected = {}
        for key in sorted(changed):
            if self.dispatcher == 'tree':
                candidates = self._index.match(key, self.counters)
            else:
                candidates = set()
                for node_id, query in self._queries.items():
                    self.counters['dispatch_scope_checks'] += 1
                    if _within(key, query.prefix):
                        candidates.add(node_id)
            membership_changed = (key in old.records) != (key in new.records)
            for node_id in candidates:
                if membership_changed or not self._queries[node_id].membership_only:
                    affected.setdefault(node_id, set()).add(key)
        return affected

    def refresh(self):
        """Atomically publish query results at one backend snapshot revision.

        Evaluation counters include failed work. On failure published states,
        fragments and checkpoint remain unchanged, and all further reads fail.
        Derived descendants become potentially dirty; ensure compares result
        revisions through the graph and suppresses unchanged-output propagation.
        """
        self._guard()
        started = time.perf_counter()
        before = self.counters.copy()
        try:
            new = self._take_snapshot()
            old = self._snapshot
            if new.revision < old.revision:
                raise ValueError('Snapshot revision moved backwards')
            if new.revision == old.revision and new.records != old.records:
                raise ValueError('Snapshot contents changed without revision advancement')
            changed = {key for key in old.records.keys() | new.records.keys()
                       if old.records.get(key) != new.records.get(key)}
            self.counters['changed_keys'] += len(changed)
            affected = self._dispatch(changed, old, new) if self.mode != 'full' else {
                node_id: set() for node_id in self._queries}
            states = dict(self._states)
            fragments_by_query = dict(self._fragments)
            output_changes = set()
            for node_id, query in self._queries.items():
                previous = states[node_id]
                if node_id in affected:
                    if self.mode in ('full', 'affected_full'):
                        fragments = self._all_fragments(query, new)
                    else:
                        fragments = dict(self._fragments[node_id])
                        for key in sorted(affected[node_id]):
                            fragments.pop(key, None)
                            if key in new.records:
                                value = self._evaluate(query, key, new.records[key])
                                if value is not None:
                                    fragments[key] = value
                    content = self._query_content(query, fragments)
                    fragments_by_query[node_id] = fragments
                else:
                    content = previous.content
                if content != previous.content:
                    output_changes.add(node_id)
                states[node_id] = replace(previous, content=content,
                    result_revision=previous.result_revision + int(content != previous.content),
                    source_checkpoint=new.revision)
            pending = list(output_changes)
            visited = set()
            while pending:
                parent = pending.pop()
                for child in self._children.get(parent, ()):
                    if child not in visited:
                        visited.add(child)
                        states[child] = replace(states[child], dirty=True)
                        pending.append(child)
            self._states, self._fragments, self._snapshot = states, fragments_by_query, new
            self.counters['changed_outputs'] += len(output_changes)
        except Exception as exc:
            self._failure = exc
            raise
        finally:
            self.counters['elapsed_seconds'] += time.perf_counter() - started
        return {key: self.counters[key] - before[key] for key in self.counters.keys() | before.keys()}
