"""Refresh deterministic read views, including previously empty query results.

No question, answer, supporting facts, or learned selector enters this module.
The backend contract is an explicit dependency signature and a pure evaluator.
Only the three audited local read tools are supported; errors propagate.
"""
import copy
from dataclasses import dataclass
import hashlib
import time

from experiments.concord_tree_native import pilot as prior
from block_context.types import SourceRef, TransformType, BlockState
from qa_agent.adapters.hotpot import match_glob
from qa_agent.tools.base import ToolResult

READ_TOOLS = frozenset(('grep', 'read_file', 'glob'))


class HotpotViews:
    def __init__(self, adapter):
        if not adapter.opaque_doc_ids:
            raise ValueError('This adapter requires opaque path-based document identities')
        self.adapter = adapter
        self.version_files = self.version_bytes = self.evaluations = 0

    def snapshot(self):
        result = {}
        for path in sorted(self.adapter.corpus_dir.glob('*.json')):
            if path.is_symlink():
                raise ValueError('Symlink in read-view domain')
            data = path.read_bytes()
            self.version_files += 1
            self.version_bytes += len(data)
            result[path.relative_to(self.adapter.instance_root).as_posix()] = hashlib.sha256(data).hexdigest()
        return result

    def dependencies(self, name, args, snapshot):
        if name not in READ_TOOLS:
            raise ValueError('Only deterministic read tools have a refresh contract')
        # The native adapter accepts titles as well as paths. Resolve through the
        # same adapter; the snapshot includes all contents for a title lookup so
        # a changed title-to-path mapping cannot go unnoticed.
        path = args.get('path')
        if path and path in snapshot:
            selected = {path: snapshot[path]}
        elif path:
            self.adapter.resolve_source_path(path)  # raises on missing resource
            selected = dict(snapshot)
        else:
            selected = dict(snapshot)
        pattern = args.get('glob') if name == 'grep' else args.get('pattern') if name == 'glob' else None
        if pattern:
            selected = {p: v for p, v in selected.items()
                        if match_glob(p, p.rsplit('/', 1)[-1], pattern)}
        # Listing depends on membership, including the empty set, not contents.
        return tuple((p, '' if name == 'glob' else v) for p, v in sorted(selected.items()))

    def evaluate(self, name, args):
        self.evaluations += 1
        if name == 'grep':
            hits = self.adapter.grep(str(args['pattern']),
                path=str(args['path']) if args.get('path') else None,
                glob=str(args['glob']) if args.get('glob') else None,
                case_insensitive=bool(args.get('case_insensitive', False)),
                fixed_strings=bool(args.get('fixed_strings', False)))
            # Match official block_context_messages, which concatenates blocks
            # without the raw ToolResult's inter-block separators.
            return ''.join(f'path: {h.path}\nline: {h.line}\n{h.context}' for h in hits) or 'No matches.'
        if name == 'read_file':
            start, end = args.get('start_line'), args.get('end_line')
            if (start is None) != (end is None):
                raise ValueError('Both line bounds are required')
            return self.adapter.read_text(str(args['path']),
                span=(int(start), int(end)) if start is not None else None)
        if name == 'glob':
            return '\n'.join(self.adapter.glob(str(args['pattern']))) or 'No matches.'
        raise ValueError('Unsupported view evaluator')


@dataclass
class View:
    name: str
    args: dict
    signature: tuple
    block: object


class ViewRegistry:
    """Wrap original tools, retaining the exact original visible read result."""
    def __init__(self, registry, runtime, backend, mode='incremental'):
        if mode not in ('incremental', 'replay_all'):
            raise ValueError('Unknown view refresh mode')
        self.registry, self.runtime, self.backend, self.mode = registry, runtime, backend, mode
        self.views = []
        self.refreshes = []
        self.failure = None

    def __getattr__(self, name):
        return getattr(self.registry, name)

    def execute(self, name, arguments):
        self.check()
        try:
            snapshot = self.backend.snapshot() if name in READ_TOOLS else None
            result = self.registry.execute(name, arguments)
            if name not in READ_TOOLS:
                return result
            if not isinstance(arguments, dict):
                raise TypeError('Expected parsed native tool arguments')
            parts = result.all_blocks()
            content = ''.join(b.content for b in parts) if parts else result.text
            if self.backend.snapshot() != snapshot:
                raise RuntimeError('Read domain changed while executing the original tool')
            signature = self.backend.dependencies(name, arguments, snapshot)
            refs = self._refs(signature, snapshot)
            block = self.runtime._add_block(content=content, transform_type=TransformType.VERBATIM,
                source_set=refs, metadata={'title': f'query view: {name}', 'query_view': True},
                owner_agent_id='qa-agent', event_id=None)
            self.views.append(View(name, copy.deepcopy(arguments), signature, block))
            return ToolResult(text=result.text, block=block, terminal=result.terminal)
        except Exception as exc:
            self.failure = f'{type(exc).__name__}: {exc}'
            raise

    def _refs(self, signature, snapshot):
        return tuple(SourceRef(object_id=p, version=snapshot[p], span=None,
                               transform_type=TransformType.VERBATIM) for p, _ in signature)

    def check(self):
        if self.failure:
            raise RuntimeError('Read-view tool failure: ' + self.failure)

    def refresh(self):
        self.check()
        started = time.perf_counter()
        snapshot = self.backend.snapshot()
        row = {'views': len(self.views), 'replayed': 0, 'changed_outputs': 0, 'changes': []}
        # Equivalent queries share one evaluation at this boundary. This saves
        # local tool work only; every original tool message remains in context.
        computed = {}
        for view in self.views:
            signature = self.backend.dependencies(view.name, view.args, snapshot)
            needs = self.mode == 'replay_all' or signature != view.signature
            if needs:
                key = prior.canonical([view.name, view.args, signature])
                if key not in computed:
                    computed[key] = self.backend.evaluate(view.name, view.args)
                    row['replayed'] += 1
                content = computed[key]
                if content != view.block.content:
                    row['changed_outputs'] += 1
                    row['changes'].append({'tool': view.name, 'block': view.block.id,
                        'before_sha256': hashlib.sha256(view.block.content.encode()).hexdigest(),
                        'after_sha256': hashlib.sha256(content.encode()).hexdigest()})
                view.block.content = content
            view.signature = signature
            view.block.source_set = self._refs(signature, snapshot)
            view.block.state = BlockState.VALID
            view.block.stale_reason = None
        # Detect a concurrent update during evaluation; never publish a mixture
        # of snapshots or silently accept a stale result.
        if self.backend.snapshot() != snapshot:
            raise RuntimeError('Read domain changed during view refresh')
        self.runtime.source_index.rebuild(self.runtime._blocks)
        row['seconds'] = time.perf_counter() - started
        self.refreshes.append(row)
        return row


class NativeProjection:
    def __init__(self, manager, record, format_suffix):
        self.manager, self.record, self.format_suffix = manager, record, format_suffix

    def __call__(self, messages, **kwargs):
        refresh = self.manager.refresh() if self.manager else None
        sent = prior.OFFICIAL_PROJECT(messages, **kwargs)
        sent = copy.deepcopy(sent)
        sent[0]['content'] += self.format_suffix
        self.record({'sent_messages': sent, 'refresh': refresh})
        return sent
