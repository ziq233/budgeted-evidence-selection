"""Agent-visible temporal policies over exact, fully reevaluated read queries.

The shared adapter owns query semantics. This experiment does not claim that
Python search reevaluation is incremental or free. Only original agent-visible
messages and public source snapshots enter this projection; no scenario,
evaluator, expected answer, or hidden user instruction is accepted here.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
import hashlib
from pathlib import Path
import sys

from experiments.concord_temporal.core import TemporalContext
from experiments.concord_temporal.sandbox import SandboxReadAdapter, query_key
from experiments.concord_view_graph.core import Snapshot

ROOT = Path(__file__).resolve().parents[2]
CONCORD = ROOT / 'reproductions/concord-migration-contract-20261013/upstream'
if str(CONCORD / 'src') not in sys.path:
    sys.path.insert(0, str(CONCORD / 'src'))
from block_context.runtime import BlockContextRuntime

MODES = ('concord_live', 'concord_history_notice', 'temporal_dual')
GUIDANCE = (
    'Tool observations describe what was observed when that call ran. '
    'If a tool result is explicitly marked HISTORICAL, use it only as evidence '
    'of what was observed then. A separately marked CURRENT result describes '
    'the same query at the stated check. A validity notice is not a tool result. '
    'When current evidence is unavailable, obtain it with the available tools. '
    'Keep following the user request and the original tool instructions.'
)


def fail_closed(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if self._failure is not None:
            raise RuntimeError('Projection is failed; create a new instance after fixing the error') from self._failure
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            self._failure = error
            raise
    return guarded


class MaterializedQueryBackend:
    """Versioned complete outputs supplied by the live public-source adapter."""
    def __init__(self):
        self.records, self.revision = {}, 0

    def publish(self, records):
        if self.records != records:
            self.revision += 1
            self.records = dict(records)

    def snapshot(self):
        return Snapshot(self.revision, self.records)


@dataclass(frozen=True)
class ReadEvent:
    call_id: str
    label: str
    view_id: str
    observed_text: str
    checkpoint: int
    immutable_block_id: str
    mutable_block_id: str
    source_hashes: tuple[tuple[str, str], ...]


class TemporalProjection:
    def __init__(self, directory, mode, adapter=None):
        if mode not in MODES:
            raise ValueError('Unknown temporal policy')
        self.mode = mode
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.runtime = BlockContextRuntime(self.directory)
        self.adapter = adapter or SandboxReadAdapter()
        self.backend = MaterializedQueryBackend()
        self.temporal = TemporalContext(self.backend)
        self.queries, self.events = {}, {}
        self.counters = Counter()
        self.audit = []
        self._failure = None

    def _path(self, view_id):
        return view_id + '.txt'

    def _refresh_outputs(self, snapshot):
        records = {}
        for view_id, (name, arguments) in self.queries.items():
            text = self.adapter.evaluate(snapshot, name, arguments).text
            records[view_id] = text
        # Evaluate every query before touching materialized files. A subsequent
        # I/O failure can leave partial files, but fail_closed prevents publishing
        # any prompt or continuing from that incomplete state.
        for view_id, text in records.items():
            path = self.directory / self._path(view_id)
            if not path.exists() or path.read_text() != text:
                path.write_text(text, encoding='utf-8')
                self.counters['materialized_writes'] += 1
                self.counters['materialized_bytes_written'] += len(text.encode())
        self.backend.publish(records)

    @fail_closed
    def record(self, call_id, tool_name, arguments, original_text, snapshot):
        if call_id in self.events:
            raise ValueError('Repeated observation ID')
        identity = query_key(tool_name, arguments)
        view_id = 'query-' + hashlib.sha256(identity.encode()).hexdigest()
        if view_id in self.queries and query_key(*self.queries[view_id]) != identity:
            raise ValueError('Query identity collision')
        is_new = view_id not in self.queries
        self.queries[view_id] = (tool_name, deepcopy(arguments))
        self._refresh_outputs(snapshot)
        if self.backend.records[view_id] != original_text:
            raise ValueError('Actual official tool output differs from captured-source reevaluation')
        # Engine registration must see the newly materialized complete query.
        self.temporal.refresh()
        if is_new:
            self.temporal.register_resource(view_id, view_id)
        self.temporal.observe_from_snapshot(call_id, view_id, self.backend.snapshot(),
                                             expected_content=original_text)
        immutable = self.runtime.create_immutable_block(original_text, event_id=call_id)
        mutable = self.runtime.read_file(self._path(view_id), event_id=call_id)
        self.events[call_id] = ReadEvent(call_id, f'E{len(self.events) + 1}', view_id,
            original_text, snapshot.checkpoint, immutable.id, mutable.id,
            tuple(sorted(snapshot.source_hashes.items())))
        self.counters['captured_read_events'] += 1

    @staticmethod
    def _dual(event, old, current, checkpoint):
        if old == current:
            return old
        return (f'[HISTORICAL observation {event.label} at event position {event.checkpoint}]\n'
                f'{old}\n[CURRENT result for the same query at event position {checkpoint}]\n{current}')

    @fail_closed
    def project(self, public_messages, snapshot):
        messages = deepcopy(public_messages)
        if not messages or messages[0]['role'] != 'system':
            raise ValueError('Expected original official system message')
        messages[0]['content'] += '\n\n' + GUIDANCE
        self._refresh_outputs(snapshot)
        changed, checked = 0, 0
        for message in messages:
            if message.get('role') != 'tool' or message.get('tool_call_id') not in self.events:
                continue
            event = self.events[message['tool_call_id']]
            if message['content'] != event.observed_text:
                raise ValueError('Original tool history was mutated before projection')
            checked += 1
            old = self.runtime.get_block(event.immutable_block_id).content
            current = self.backend.records[event.view_id]
            changed += int(old != current)
            if self.mode == 'temporal_dual':
                pair = self.temporal.pair(event.call_id)
                candidate = self._dual(event, pair.historical.content, pair.current.content, snapshot.checkpoint)
                # Strong existing-Concord composition, evaluated on the exact
                # same history: immutable original plus freshly read live block.
                fresh = self.runtime.read_file(self._path(event.view_id))
                self.runtime.validate_before_use(fresh.id)
                if not fresh.is_valid():
                    raise ValueError('Fresh official read was unexpectedly invalid')
                reference = self._dual(event, old, fresh.content, snapshot.checkpoint)
                if candidate != reference:
                    raise AssertionError('Temporal output differs from strong official composition')
                self.counters['strong_concord_exact_equivalence_checks'] += 1
                message['content'] = candidate
            elif self.mode == 'concord_history_notice':
                message['content'] = old if old == current else (
                    f'[HISTORICAL observation {event.label} at event position {event.checkpoint}]\n{old}\n'
                    '[CURRENT CHECK: this query result has changed. The text above is historical; '
                    'a fresh tool call is required for current values.]')
            else:
                block = self.runtime.validate_before_use(event.mutable_block_id)
                document = self.runtime.new_document()
                document.add_block(block)
                rendered = document.render_safe().text
                if old == current and block.is_valid():
                    message['content'] = rendered
                else:
                    message['content'] = f'[CURRENT CHECK for observation {event.label}]\n{rendered}'
                if block.is_valid() and block.content != current:
                    self.counters['valid_but_not_complete_current_result'] += 1
        self.counters['projections'] += 1
        self.counters['checked_observation_exposures'] += checked
        self.counters['changed_observation_exposures'] += changed
        self.audit.append({'checkpoint': snapshot.checkpoint, 'source_hashes': snapshot.source_hashes,
                           'checked_observations': checked, 'changed_observations': changed,
                           'projected_sha256': hashlib.sha256(repr(messages).encode()).hexdigest()})
        return messages

    def report(self):
        return {'policy': self.mode, 'counters': dict(self.counters),
                'adapter': dict(self.adapter.counters), 'temporal': dict(self.temporal.counters),
                'view_engine': dict(self.temporal.live_counters), 'projections': self.audit}
