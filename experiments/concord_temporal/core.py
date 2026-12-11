"""Explicit historical observations and separately maintained live query views.

History is immutable evidence of what a tool observed at one supplied snapshot.
A current view is evaluated at a new backend snapshot boundary; it does not
promise the source remains unchanged afterwards. No model infers temporal
intent, dependencies, query semantics, or correctness from answer labels.

Adapters must acquire complete, coherent snapshots and declare trusted pure,
total PartitionQuery operators. Empty query results are valid. A required key
is an explicit resource-existence contract, not an inferred query membership
requirement. Full-snapshot discovery costs remain those of the backend.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType

from experiments.concord_view_graph.core import Engine, PartitionQuery, Snapshot


class TemporalError(RuntimeError):
    """An explicit temporal read cannot satisfy its declared contract."""


class UnknownObservation(TemporalError, KeyError):
    """The requested event or live view was never registered here."""


class CurrentStateUnavailable(TemporalError):
    """Current validation failed; the original error is preserved as __cause__."""


class ObservationMismatch(TemporalError):
    """An adapter's supplied output differs from the declared snapshot query."""


class DeletedObservation(TemporalError):
    def __init__(self, view_id, missing_keys, source_checkpoint):
        self.view_id = view_id
        self.missing_keys = tuple(missing_keys)
        self.source_checkpoint = source_checkpoint
        super().__init__(f'Required resource absent for view {view_id!r} at checkpoint {source_checkpoint}')


class ChangedObservation(TemporalError):
    def __init__(self, historical, current):
        self.historical = historical
        self.current = current
        super().__init__(f'Event {historical.event_id!r} is not the current value of view {historical.view_id!r}')


def _identifier(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Observation and view identifiers must be nonempty strings')


def _fields(view_id, content, result_revision, snapshot):
    _identifier(view_id)
    if not isinstance(content, str):
        raise TypeError('Observation content must be text')
    if not isinstance(snapshot, Snapshot):
        raise TypeError('Observation requires an immutable Snapshot')
    if result_revision is not None and (type(result_revision) is not int or result_revision < 1):
        raise ValueError('Result revision must be a positive integer or unknown (None)')


@dataclass(frozen=True)
class LiveObservation:
    view_id: str
    content: str
    result_revision: int
    snapshot: Snapshot

    def __post_init__(self):
        _fields(self.view_id, self.content, self.result_revision, self.snapshot)
        if self.result_revision is None:
            raise ValueError('Published live views require a result revision')

    @property
    def source_checkpoint(self):
        return self.snapshot.revision


@dataclass(frozen=True)
class EventObservation:
    event_id: str
    view_id: str
    content: str
    result_revision: int | None
    snapshot: Snapshot

    def __post_init__(self):
        _identifier(self.event_id)
        _fields(self.view_id, self.content, self.result_revision, self.snapshot)

    @property
    def source_checkpoint(self):
        return self.snapshot.revision


@dataclass(frozen=True)
class ObservationPair:
    historical: EventObservation
    current: LiveObservation

    @property
    def changed(self):
        # Checkpoints may advance while the exact observed result remains equal.
        return self.historical.content != self.current.content


class TemporalContext:
    """Link immutable events to explicit current views without rewriting history.

    ``current`` returns a new value even when it differs from an earlier event.
    ``validate_for_current`` instead rejects reuse of a changed historical value.
    ``historical`` remains usable when the current-source engine has failed: that
    is an explicit historical read, never an automatic stale-value fallback.

    The live Engine latches acquisition/evaluation failures. Create a new context
    after fixing such a failure; this class never switches maintenance policies.
    """
    def __init__(self, backend, mode='incremental', dispatcher='tree'):
        self._lock = RLock()
        self._engine = Engine(backend, mode=mode, dispatcher=dispatcher)
        self._queries = {}
        self._required = {}
        self._events = {}
        initial = self._engine.snapshot
        self._known_snapshots = {initial.revision: initial}
        self._latest_checkpoint = initial.revision
        self._live_failure = None
        self.counters = Counter()

    def _query(self, view_id):
        if view_id not in self._queries:
            raise UnknownObservation(f'Unknown view: {view_id!r}')
        return self._queries[view_id]

    def _event(self, event_id):
        if event_id not in self._events:
            raise UnknownObservation(f'Unknown event: {event_id!r}')
        return self._events[event_id]

    def _new_event(self, event_id):
        _identifier(event_id)
        if event_id in self._events:
            raise ValueError('Event identifiers are immutable and cannot be reused')

    def _check_resources(self, view_id, snapshot):
        missing = tuple(key for key in self._required[view_id] if key not in snapshot.records)
        if missing:
            raise DeletedObservation(view_id, missing, snapshot.revision)

    def _check_snapshot_identity(self, snapshot):
        known = self._known_snapshots.get(snapshot.revision)
        if known is not None and known.records != snapshot.records:
            raise ObservationMismatch('One source revision identifies two different snapshots')

    def _remember_snapshot(self, snapshot):
        self._check_snapshot_identity(snapshot)
        self._known_snapshots[snapshot.revision] = snapshot
        self._latest_checkpoint = max(self._latest_checkpoint, snapshot.revision)

    def register_view(self, query, required_keys=()):
        """Register a total query; require explicit keys only for resource existence.

        Query reducers must accept an empty map, including when a required key
        disappears. Resource absence is classified separately after evaluation.
        """
        with self._lock:
            if not isinstance(query, PartitionQuery):
                raise TypeError('Expected PartitionQuery')
            if query.query_id in self._queries:
                raise ValueError('A view contract cannot be replaced')
            if not isinstance(required_keys, tuple):
                raise TypeError('required_keys must be a tuple of canonical resource keys')
            if len(set(required_keys)) != len(required_keys):
                raise ValueError('Duplicate required resource key')
            Snapshot(0, {key: '' for key in required_keys})  # shared key validation
            self._engine.register_query(query)
            self._queries[query.query_id] = query
            self._required[query.query_id] = required_keys

    def register_resource(self, view_id, key):
        """Register exact resource content; deletion is distinct from empty text."""
        Snapshot(0, {key: ''})
        self.register_view(PartitionQuery(view_id, key,
            lambda candidate, value: value if candidate == key else None,
            lambda fragments: ''.join(fragments.values())), required_keys=(key,))

    def refresh(self):
        """Acquire one snapshot and atomically maintain the registered live views."""
        with self._lock:
            if self._live_failure is not None:
                raise CurrentStateUnavailable('Current query state is failed; create a new context') from self._live_failure
            try:
                metrics = self._engine.refresh()
                snapshot = self._engine.snapshot
                if snapshot.revision < self._latest_checkpoint:
                    raise ObservationMismatch('Current source checkpoint precedes an already captured observation')
                self._remember_snapshot(snapshot)
                return metrics
            except Exception as exc:
                self._live_failure = exc
                raise CurrentStateUnavailable('Current query validation failed; no stale output returned') from exc

    def current(self, view_id):
        """Return the complete view at this read's acquired snapshot checkpoint."""
        with self._lock:
            self._query(view_id)
            self.refresh()
            state, snapshot = self._engine.read(view_id), self._engine.snapshot
            self._check_resources(view_id, snapshot)
            self.counters['current_reads'] += 1
            return LiveObservation(view_id, state.content, state.result_revision, snapshot)

    def _record(self, event_id, view_id, content, revision, snapshot, expected_content):
        if expected_content is not None:
            if not isinstance(expected_content, str):
                raise TypeError('expected_content must be text or None')
            if expected_content != content:
                raise ObservationMismatch('Tool output does not equal its declared query at the captured snapshot')
        event = EventObservation(event_id, view_id, content, revision, snapshot)
        self._remember_snapshot(snapshot)
        self._events[event_id] = event
        self.counters['recorded_events'] += 1
        return event

    def observe(self, event_id, view_id, expected_content=None):
        """Capture a new event from exactly one refreshed live query snapshot."""
        with self._lock:
            self._new_event(event_id)
            live = self.current(view_id)
            return self._record(event_id, view_id, live.content, live.result_revision,
                                live.snapshot, expected_content)

    def observe_from_snapshot(self, event_id, view_id, snapshot, expected_content=None):
        """Capture an adapter's transaction snapshot without taking a newer one.

        The adapter attests snapshot completeness/coherence. We reevaluate the
        declared query and, when supplied, check its actual tool output. This
        does not advance the live engine or fabricate a local result revision
        for an externally supplied historical snapshot.
        """
        with self._lock:
            self._new_event(event_id)
            query = self._query(view_id)
            if not isinstance(snapshot, Snapshot):
                raise TypeError('Expected an immutable Snapshot')
            self._check_snapshot_identity(snapshot)
            self._check_resources(view_id, snapshot)
            fragments = {}
            for key, value in sorted(snapshot.records.items()):
                if not query.prefix or key == query.prefix or key.startswith(query.prefix + '/'):
                    self.counters['event_part_evaluations'] += 1
                    fragment = query.evaluator(key, '' if query.membership_only else value)
                    if fragment is not None and not isinstance(fragment, str):
                        raise TypeError('Partition evaluator must return str or None')
                    if fragment is not None:
                        fragments[key] = fragment
            self.counters['event_reductions'] += 1
            content = query.reducer(MappingProxyType(fragments))
            if not isinstance(content, str):
                raise TypeError('View reducer must return text')
            return self._record(event_id, view_id, content, None, snapshot, expected_content)

    def historical(self, event_id):
        """Return the immutable original observation, without contacting a source."""
        with self._lock:
            event = self._event(event_id)
            self.counters['historical_reads'] += 1
            return event

    def pair(self, event_id):
        """Return separate old/current observations; deletion and unknown fail."""
        with self._lock:
            historical = self._event(event_id)
            return ObservationPair(historical, self.current(historical.view_id))

    def validate_for_current(self, event_id):
        """Reject current reuse when the original result has changed or vanished."""
        pair = self.pair(event_id)
        if pair.changed:
            raise ChangedObservation(pair.historical, pair.current)
        return pair.current

    @property
    def events(self):
        with self._lock:
            return MappingProxyType(dict(self._events))

    @property
    def live_counters(self):
        with self._lock:
            return MappingProxyType(dict(self._engine.counters))
