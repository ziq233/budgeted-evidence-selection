"""Exact, isolated reevaluation of two official ToolSandbox read queries.

Only current CONTACT and MESSAGING relation snapshots are copied. Conversation,
hidden-user instructions, evaluator objects, and the source interactive console
are never copied into the evaluator. The official functions execute against a
new context, with tracing disabled, so refreshes cannot affect grading traces.

Like upstream ToolSandbox's global execution context, this adapter is intended
for synchronous single-threaded execution. It is not a concurrent transaction
or a remote-tool cache. Unknown tools and invalid calls raise errors.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'reproductions/toolsandbox/upstream'
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

import polars as pl
from tool_sandbox.common.execution_context import (
    DatabaseNamespace, ExecutionContext, new_context,
)
from tool_sandbox.tools.contact import search_contacts
from tool_sandbox.tools.messaging import search_messages

TOOLS = {'search_contacts': (DatabaseNamespace.CONTACT, search_contacts),
         'search_messages': (DatabaseNamespace.MESSAGING, search_messages)}
RELATIONS = (DatabaseNamespace.CONTACT, DatabaseNamespace.MESSAGING)


def _json(value: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                      sort_keys=sort_keys, allow_nan=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def query_key(tool_name: str, arguments: Mapping[str, Any]) -> str:
    """Canonical public query identity; no result or evaluator field involved."""
    _validate_query(tool_name, arguments)
    return _json({'tool': tool_name, 'arguments': dict(arguments)}, sort_keys=True)


def _validate_query(tool_name: str, arguments: Mapping[str, Any]) -> None:
    if tool_name not in TOOLS:
        raise KeyError('Unsupported read query: ' + tool_name)
    if not isinstance(arguments, Mapping) or not all(isinstance(k, str) for k in arguments):
        raise TypeError('Query arguments must be a mapping with string keys')
    inspect.signature(TOOLS[tool_name][1]).bind(**dict(arguments))
    _json(dict(arguments), sort_keys=True)


@dataclass(frozen=True)
class ReadSnapshot:
    checkpoint: int
    relations_json: tuple[tuple[str, str], ...]

    def rows(self, namespace: str | DatabaseNamespace) -> list[dict[str, Any]]:
        for name, rows_json in self.relations_json:
            if name == namespace:
                return json.loads(rows_json)
        raise KeyError(namespace)

    @property
    def source_hashes(self) -> dict[str, str]:
        return {name: _sha(rows_json) for name, rows_json in self.relations_json}

    @property
    def row_counts(self) -> dict[str, int]:
        return {name: len(json.loads(rows_json)) for name, rows_json in self.relations_json}


@dataclass(frozen=True)
class QueryResult:
    tool_name: str
    arguments_json: str
    checkpoint: int
    namespace: str
    source_hash: str
    result_json: str
    text: str

    @property
    def value(self) -> list[dict[str, Any]]:
        # A caller may mutate its return value without changing the saved result.
        return json.loads(self.result_json)


@dataclass(frozen=True)
class PublicReadCall:
    call_id: str
    tool_name: str
    arguments_json: str
    assistant_message_index: int

    @property
    def arguments(self) -> dict[str, Any]:
        return json.loads(self.arguments_json)


def observe_public_calls(messages: Sequence[Mapping[str, Any]]) -> tuple[PublicReadCall, ...]:
    """Extract only supported reads from an already agent-visible wire history.

    This function does not retrieve or filter raw benchmark messages. The caller
    must pass the official agent-visible export. Non-read calls are outside this
    adapter's scope and are never executed or parsed as query candidates.
    """
    result, seen = [], set()
    for index, message in enumerate(messages):
        if message.get('role') != 'assistant':
            continue
        for call in message.get('tool_calls') or ():
            function = call['function']
            name = function['name']
            if name not in TOOLS:
                continue
            if call['type'] != 'function':
                raise ValueError('Read query must be an explicit function call')
            arguments = json.loads(function['arguments'])
            _validate_query(name, arguments)
            call_id = call['id']
            if not isinstance(call_id, str) or call_id in seen:
                raise ValueError('Missing or repeated read-query call identifier')
            seen.add(call_id)
            result.append(PublicReadCall(call_id, name, _json(arguments, sort_keys=True), index))
    return tuple(result)


class SandboxReadAdapter:
    supported_tools = frozenset(TOOLS)

    def __init__(self) -> None:
        self.counters = {'snapshots': 0, 'snapshot_rows': 0, 'snapshot_bytes': 0,
                         'snapshot_seconds': 0.0, 'query_attempts': 0,
                         'query_successes': 0, 'query_failures': 0,
                         'query_result_bytes': 0, 'query_seconds': 0.0}

    def capture(self, context: ExecutionContext) -> ReadSnapshot:
        """Capture complete relation state, without reading conversation bodies.

        Checkpoint is upstream's current event position, including the pending
        tool's state update. Relation hashes preserve row and column ordering.
        Full scans and bytes are counted even when nothing changed.
        """
        start = time.monotonic()
        checkpoint = context.max_sandbox_message_index + 1
        relations = tuple((str(ns), _json(context.get_database(ns).to_dicts())) for ns in RELATIONS)
        if context.max_sandbox_message_index + 1 != checkpoint:
            raise RuntimeError('ToolSandbox advanced while capturing relations')
        snapshot = ReadSnapshot(checkpoint, relations)
        self.counters['snapshots'] += 1
        self.counters['snapshot_rows'] += sum(snapshot.row_counts.values())
        self.counters['snapshot_bytes'] += sum(len(payload.encode('utf-8')) for _, payload in relations)
        self.counters['snapshot_seconds'] += time.monotonic() - start
        return snapshot

    def evaluate(self, snapshot: ReadSnapshot, tool_name: str,
                 arguments: Mapping[str, Any]) -> QueryResult:
        """Run the unchanged official function against the captured relations.

        `text` is repr(value), matching the official generated Python's
        print(repr(response)) and execution environment's trailing-newline removal.
        No exception is converted to an empty result or a previous result.
        """
        start = time.monotonic()
        self.counters['query_attempts'] += 1
        try:
            _validate_query(tool_name, arguments)
            # Constructing an empty context avoids copying hidden dialogue or
            # user/evaluator console state. Only the two approved relations enter.
            isolated = ExecutionContext(tool_allow_list=list(TOOLS))
            isolated.trace_tool = False
            for namespace in RELATIONS:
                schema = {name: dtype for name, dtype in ExecutionContext.dbs_schemas[namespace].items()
                          if name != 'sandbox_message_index'}
                dataframe = pl.DataFrame(snapshot.rows(namespace), schema=schema)
                isolated.update_database(namespace, dataframe)
            namespace, function = TOOLS[tool_name]
            with new_context(isolated):
                value = function(**dict(arguments))
            if not isinstance(value, list):
                raise TypeError('Official read query returned an unexpected result type')
            text = repr(value)
            result = QueryResult(tool_name, _json(dict(arguments), sort_keys=True), snapshot.checkpoint,
                                 str(namespace), snapshot.source_hashes[str(namespace)], _json(value), text)
            self.counters['query_successes'] += 1
            self.counters['query_result_bytes'] += len(text.encode('utf-8'))
            return result
        except Exception:
            self.counters['query_failures'] += 1
            raise
        finally:
            self.counters['query_seconds'] += time.monotonic() - start
