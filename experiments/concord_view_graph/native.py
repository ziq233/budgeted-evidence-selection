"""Exact Hotpot tool views backed by the generic partition query engine.

This is an adapter, not a new prompt policy. Historical tool messages retain
their complete current query results. Optional independent full-query checks
are audit work and are counted separately from candidate snapshot discovery.
"""
from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path
import re
import time

from experiments.concord_query_refresh.views import HotpotViews, prior, READ_TOOLS
from experiments.concord_holdout.projection import FORMAT
from block_context.types import SourceRef, TransformType, BlockState
from qa_agent.adapters.hotpot import match_glob
from qa_agent.tools.base import ToolResult
from .backends import FileSnapshotBackend
from .core import Engine, PartitionQuery, Snapshot


DOMAIN = 'corpus/original'


class HotpotSnapshotBackend:
    """Scan the real document domain; never load task metadata or gold labels."""
    def __init__(self, adapter):
        if not adapter.opaque_doc_ids:
            raise ValueError('Hotpot view adapter requires opaque document paths')
        self.files = FileSnapshotBackend(adapter.corpus_dir)

    @property
    def counters(self):
        return self.files.counters

    def snapshot(self):
        snap = self.files.snapshot()
        records = {DOMAIN + '/' + key: value for key, value in snap.records.items()
                   if '/' not in key and key.endswith('.json')}
        # Official glob also loads every JSON document before listing paths.
        # Membership-only evaluation must not conceal a malformed resource.
        started = time.perf_counter()
        try:
            for key, value in records.items():
                self.counters['document_validations'] += 1
                self.counters['document_validation_bytes'] += len(value.encode())
                _document(key, value)
        finally:
            self.counters['document_validation_seconds'] += time.perf_counter() - started
        return Snapshot(snap.revision, records)


def _document(key, raw):
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError('Document must be a JSON object')
    title = value.get('title') or Path(key).stem
    if not isinstance(title, str):
        raise TypeError('Document title must be text')
    lines = value.get('lines')
    text = '\n'.join(lines) if lines else '\n'.join(
        f'{i + 1}. {sentence}' for i, sentence in enumerate(value.get('sentences', [])))
    return {'path': key, 'title': title, 'text': text}


def _resolve(documents, source):
    wanted_path = source.strip().lower()
    for doc in documents:
        if doc['path'].lower() == wanted_path:
            return doc
    # The official title map is populated in sorted path order; last wins.
    titled = [doc for doc in documents if doc['title'].lower() == source.lower()]
    if titled:
        return titled[-1]
    raise FileNotFoundError('Unknown source in query view: ' + source)


def query_contract(name, arguments, query_id):
    """Independent exact evaluator for original read_file/grep/glob semantics."""
    args = copy.deepcopy(arguments)
    if name not in READ_TOOLS:
        raise ValueError('Unsupported native query tool')
    source = str(args['path']) if args.get('path') else None
    if name == 'read_file':
        if source is None:
            raise ValueError('read_file requires a path')
        start, end = args.get('start_line'), args.get('end_line')
        if (start is None) != (end is None):
            raise ValueError('Both line bounds are required')
        def evaluate(key, value):
            doc = _document(key, value)
            return json.dumps(doc, ensure_ascii=False)
        def reduce(parts):
            doc = _resolve([json.loads(v) for v in parts.values()], source)
            if start is None:
                return doc['text']
            return '\n'.join(doc['text'].splitlines()[int(start)-1:int(end)])
        return PartitionQuery(query_id, DOMAIN, evaluate, reduce)
    if name == 'glob':
        pattern = str(args['pattern'])
        def evaluate(key, value):
            return key if match_glob(key, Path(key).name, pattern) else None
        def reduce(parts):
            return '\n'.join(list(parts.values())[:100]) or 'No matches.'
        return PartitionQuery(query_id, DOMAIN, evaluate, reduce, membership_only=True)
    pattern = str(args['pattern'])
    flags = re.IGNORECASE if bool(args.get('case_insensitive', False)) else 0
    regex = re.compile(re.escape(pattern) if bool(args.get('fixed_strings', False)) else pattern, flags)
    glob = str(args['glob']) if args.get('glob') else None
    def evaluate(key, value):
        doc = _document(key, value)
        lines = doc['text'].splitlines()
        hits = []
        if not glob or match_glob(key, Path(key).name, glob):
            for index, line in enumerate(lines, 1):
                if not regex.search(line):
                    continue
                start, end = max(1, index-2), min(len(lines), index+2)
                context = '\n'.join(
                    f'{">" if n == index else " "} {n}: {lines[n-1]}'
                    for n in range(start, end+1))
                hits.append(f'path: {key}\nline: {index}\n{context}')
        if not hits and source is None:
            return None
        return json.dumps({'path': key, 'title': doc['title'], 'hits': hits}, ensure_ascii=False)
    def reduce(parts):
        documents = [json.loads(value) for value in parts.values()]
        if source is not None:
            documents = [_resolve(documents, source)]
        hits = [hit for doc in documents for hit in doc['hits']]
        return ''.join(hits[:100]) or 'No matches.'
    return PartitionQuery(query_id, DOMAIN, evaluate, reduce)


def _refs(name, args, snapshot):
    records = snapshot.records
    path = args.get('path')
    if path and path in records:
        selected = {path: records[path]}
    elif path:
        _resolve([_document(key, value) for key, value in records.items()], str(path))
        selected = dict(records)
    else:
        selected = dict(records)
    pattern = args.get('glob') if name == 'grep' else args.get('pattern') if name == 'glob' else None
    if pattern:
        selected = {key: value for key, value in selected.items()
                    if match_glob(key, Path(key).name, pattern)}
    return tuple(SourceRef(object_id=key, version=hashlib.sha256(value.encode()).hexdigest(),
                           span=None, transform_type=TransformType.VERBATIM)
                 for key, value in sorted(selected.items()))


@dataclass
class NativeView:
    name: str
    args: dict
    query_id: str
    block: object


class NativeViewRegistry:
    """Publish complete refreshed views only after every staged check succeeds."""
    def __init__(self, registry, runtime, adapter, *, mode='incremental', dispatcher='tree', verify_oracle=False):
        self.registry, self.runtime = registry, runtime
        self.backend = HotpotSnapshotBackend(adapter)
        self.engine = Engine(self.backend, mode=mode, dispatcher=dispatcher)
        self.oracle = HotpotViews(adapter) if verify_oracle else None
        self.views, self.refreshes = [], []
        self.registered = set()
        self.failure = None

    def __getattr__(self, name):
        return getattr(self.registry, name)

    def check(self):
        if self.failure is not None:
            raise RuntimeError('Native view failure: ' + self.failure)

    def _consistent(self, frozen):
        after = self.backend.snapshot()
        if after.revision != frozen.revision or after.records != frozen.records:
            raise RuntimeError('Read domain changed during native view boundary')

    def execute(self, name, arguments):
        self.check()
        try:
            if name not in READ_TOOLS:
                return self.registry.execute(name, arguments)
            if not isinstance(arguments, dict):
                raise TypeError('Expected parsed native tool arguments')
            self.engine.refresh()
            frozen = self.engine.snapshot
            result = self.registry.execute(name, arguments)
            self._consistent(frozen)
            parts = result.all_blocks()
            original = ''.join(block.content for block in parts) if parts else result.text
            query_id = 'view-' + hashlib.sha256(prior.canonical([name, arguments])).hexdigest()
            if query_id not in self.registered:
                state = self.engine.register_query(query_contract(name, arguments, query_id))
                self.registered.add(query_id)
            else:
                state = self.engine.ensure(query_id)
            if state.content != original:
                raise AssertionError('Initial complete query differs from official tool result')
            refs = _refs(name, arguments, frozen)
            block = self.runtime._add_block(content=state.content,
                transform_type=TransformType.VERBATIM, source_set=refs,
                metadata={'title': f'query view: {name}', 'query_view': True},
                owner_agent_id='qa-agent', event_id=None)
            self.views.append(NativeView(name, copy.deepcopy(arguments), query_id, block))
            return ToolResult(text=result.text, block=block, terminal=result.terminal)
        except Exception as exc:
            self.failure = f'{type(exc).__name__}: {exc}'
            raise

    def refresh(self):
        self.check()
        try:
            metrics = self.engine.refresh()
            frozen = self.engine.snapshot
            staged, checks = [], 0
            for view in self.views:
                state = self.engine.ensure(view.query_id)
                if self.oracle is not None:
                    if self.oracle.evaluate(view.name, view.args) != state.content:
                        raise AssertionError('Candidate differs from independent complete-query oracle')
                    checks += 1
                staged.append((view, state.content, _refs(view.name, view.args, frozen), state.result_revision))
            self._consistent(frozen)
            changed = sum(view.block.content != content for view, content, refs, revision in staged)
            shadow_blocks = dict(self.runtime._blocks)
            for view, content, refs, revision in staged:
                shadow = copy.copy(view.block)
                shadow.content, shadow.source_set = content, refs
                shadow.state, shadow.stale_reason = BlockState.VALID, None
                shadow_blocks[shadow.id] = shadow
            next_index = copy.deepcopy(self.runtime.source_index)
            next_index.rebuild(shadow_blocks)
            # All fallible checks and index construction precede publication.
            # The native loop is serial; this is not a concurrent-reader API.
            for view, content, refs, revision in staged:
                view.block.content = content
                view.block.source_set = refs
                view.block.state = BlockState.VALID
                view.block.stale_reason = None
            self.runtime.source_index.by_source = next_index.by_source
            report = {'engine': dict(metrics), 'views': len(staged), 'changed_view_outputs': changed,
                      'oracle_evaluations': checks, 'snapshot_revision': frozen.revision,
                      'backend_discovery_cumulative': dict(self.backend.counters),
                      'query_states': [{'query_id': view.query_id, 'result_revision': revision,
                          'content_sha256': hashlib.sha256(content.encode()).hexdigest()}
                          for view, content, refs, revision in staged]}
            self.refreshes.append(report)
            return report
        except Exception as exc:
            self.failure = f'{type(exc).__name__}: {exc}'
            raise


class NativeProjection:
    def __init__(self, official, manager, record, format_suffix=FORMAT):
        self.official, self.manager, self.record = official, manager, record
        self.format_suffix = format_suffix

    def __call__(self, messages, **kwargs):
        refresh = self.manager.refresh()
        sent = copy.deepcopy(self.official(messages, **kwargs))
        sent[0]['content'] += self.format_suffix
        self.record({'sent_messages': sent, 'refresh': refresh})
        return sent
