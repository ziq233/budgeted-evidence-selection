"""Constructed temporal contracts against official immutable + fresh-read use.

No model is called. File and SQLite fixtures exercise identical declared query
semantics. Complete current results are materialized for *all* Concord arms by
the same independent full-query oracle. This adapter is not attributed to the
official library. Official immutable history plus a fresh read is a strong
baseline and is expected to match linked historical/current observations.
The common block/file carrier is a JSON string, decoded after retrieval:
upstream blocks cannot be empty and read_file rejects zero-byte files. Encoding is
declared in advance for every value/arm, not a fallback after a read failure.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from .core import DeletedObservation, TemporalContext
from experiments.concord_view_graph.backends import FileSnapshotBackend, SQLiteSnapshotBackend
from experiments.concord_view_graph.core import PartitionQuery

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT/'reproductions/concord-migration-contract-20261013/upstream'
sys.path.insert(0, str(UPSTREAM/'src'))
from block_context.runtime import BlockContextRuntime


CASES = (
    ('resource_unchanged', 'resource', True, [{'docs/a': 'old'}, {'docs/a': 'old'}]),
    ('resource_changed', 'resource', True, [{'docs/a': 'old'}, {'docs/a': 'new'}]),
    ('resource_restored', 'resource', True, [{'docs/a': 'old'}, {'docs/a': 'new'}, {'docs/a': 'old'}]),
    ('resource_deleted', 'resource', True, [{'docs/a': 'old'}, {}]),
    ('resource_empty_text', 'resource', True, [{'docs/a': ''}, {'docs/a': ''}]),
    ('query_stays_empty', 'query', True, [{}, {'docs/a': 'ordinary'}]),
    ('negative_to_new_match', 'query', True, [{}, {'docs/a': 'match new'}]),
    ('old_nonhit_enters', 'query', True, [{'docs/a': 'match a', 'docs/b': 'ordinary'},
                                        {'docs/a': 'match a', 'docs/b': 'match b'}]),
    ('same_output_membership_swap', 'query', False, [{'docs/a': 'match'}, {'docs/b': 'match'}]),
    ('all_hits_leave', 'query', True, [{'docs/a': 'match'}, {'docs/a': 'ordinary'}]),
    ('outside_scope_change', 'query', True, [{'docs/a': 'match', 'docs2/a': 'x'},
                                           {'docs/a': 'match', 'docs2/a': 'match outside'}]),
    ('new_matching_member', 'query', True, [{'docs/a': 'match a'},
                                          {'docs/a': 'match a', 'docs/b': 'match b'}]),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def oracle(records, kind, include_keys):
    """Independent direct evaluation; does not call candidate query code."""
    if kind == 'resource':
        if 'docs/a' not in records:
            return {'status': 'deleted', 'content': None}
        return {'status': 'available', 'content': records['docs/a']}
    values = []
    for key in sorted(records):
        if (key == 'docs' or key.startswith('docs/')) and 'match' in records[key]:
            values.append(key + '=' + records[key] if include_keys else records[key])
    return {'status': 'available', 'content': '\n'.join(values)}


class Fixture:
    """Own newly created fixture files only; never modifies preexisting inputs."""
    def __init__(self, root, kind):
        self.root, self.kind, self.previous = root, kind, set()
        root.mkdir(parents=True, exist_ok=False)
        if kind == 'files':
            self.data = root/'data'
            self.data.mkdir()
        elif kind == 'sqlite':
            self.data = root/'records.sqlite'
            with sqlite3.connect(self.data) as connection:
                connection.execute('CREATE TABLE resource_records (resource_key TEXT PRIMARY KEY, content TEXT NOT NULL)')
        else:
            raise ValueError(kind)

    def replace(self, records):
        if self.kind == 'files':
            for key in self.previous - records.keys():
                (self.data/key).unlink()  # deletion applies only to this probe's newly created fixture
            for key, value in records.items():
                path = self.data/key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)
        else:
            with sqlite3.connect(self.data) as connection:
                connection.execute('DELETE FROM resource_records')  # isolated new probe database
                connection.executemany('INSERT INTO resource_records VALUES (?, ?)', records.items())
        self.previous = set(records)

    def backend(self):
        return FileSnapshotBackend(self.data) if self.kind == 'files' else SQLiteSnapshotBackend(self.data)


def run_case(root, backend_kind, case):
    name, kind, include_keys, states = case
    fixture = Fixture(root, backend_kind)
    fixture.replace(states[0])
    candidate_backend, baseline_backend = fixture.backend(), fixture.backend()
    context = TemporalContext(candidate_backend)
    if kind == 'resource':
        context.register_resource('view', 'docs/a')
    else:
        context.register_view(PartitionQuery('view', 'docs',
            lambda key, value: value if 'match' in value else None,
            lambda parts: '\n'.join(f'{key}={value}' if include_keys else value
                                    for key, value in parts.items())))
    runtime = BlockContextRuntime(root/'official_materialized_query')
    initial = oracle(baseline_backend.snapshot().records, kind, include_keys)
    if initial['status'] != 'available':
        raise AssertionError('Probe requires an initial available observation')
    runtime.write_file('view.txt', json.dumps(initial['content'], ensure_ascii=False), create=True)
    mutable = runtime.read_file('view.txt')
    immutable = runtime.create_immutable_block(json.dumps(initial['content'], ensure_ascii=False))
    historical = context.observe('first_event', 'view', expected_content=initial['content'])
    rows = []
    for step, records in enumerate(states[1:], 1):
        fixture.replace(records)
        baseline_snapshot = baseline_backend.snapshot()
        if dict(baseline_snapshot.records) != records:
            raise AssertionError('Backend snapshot differs from written fixture')
        fresh = oracle(baseline_snapshot.records, kind, include_keys)
        if fresh['status'] == 'deleted':
            (runtime.workspace_root/'view.txt').unlink()  # this probe's materialized exact resource only
        else:
            runtime.write_file('view.txt', json.dumps(fresh['content'], ensure_ascii=False),
                               create=not (runtime.workspace_root/'view.txt').exists())
        old_block = runtime.validate_before_use(immutable.id)
        old_content = json.loads(old_block.content)
        if not old_block.is_valid() or old_content != initial['content']:
            raise AssertionError('Official immutable history changed')
        # The strong baseline explicitly performs a new official current read.
        try:
            current_block = runtime.read_file('view.txt')
            official_current = {'status': 'available', 'content': json.loads(current_block.content)}
        except FileNotFoundError:
            official_current = {'status': 'deleted', 'content': None}
        if official_current != fresh:
            raise AssertionError('Official fresh read differs from materialized complete oracle')
        try:
            current = context.current('view')
            linked_current = {'status': 'available', 'content': current.content}
        except DeletedObservation:
            linked_current = {'status': 'deleted', 'content': None}
        linked_historical = context.historical('first_event').content
        if linked_historical != historical.content or linked_historical != old_content:
            raise AssertionError('Historical candidate and official immutable output differ')
        if linked_current != official_current:
            raise AssertionError('Linked current and strong baseline differ')
        # Record stock mutable retention separately. Safe omission is not a
        # correctness failure and is never relabeled as stale-answer behavior.
        try:
            retained = runtime.validate_before_use(mutable.id)
            mutable_state = {'state': str(retained.state), 'is_valid': retained.is_valid(),
                             'visible_content': json.loads(retained.content) if retained.is_valid() else None}
        except FileNotFoundError:
            mutable_state = {'state': 'source_deleted', 'is_valid': False, 'visible_content': None}
        rows.append({'case': name, 'backend': backend_kind, 'step': step,
            'complete_query_oracle': fresh, 'official_mutable_original_block': mutable_state,
            'official_immutable_plus_fresh_read': {'historical': old_content, 'current': official_current},
            'prior_live_query': official_current,
            'linked_historical_plus_current': {'historical': linked_historical, 'current': linked_current},
            'strong_baseline_equal': True})
    return {'case': name, 'backend': backend_kind, 'steps': rows,
            'candidate_backend_discovery': dict(candidate_backend.counters),
            'complete_baseline_discovery': dict(baseline_backend.counters),
            'candidate_live_work': dict(context.live_counters), 'candidate_event_work': dict(context.counters)}


def run(output):
    official_manifest = UPSTREAM.parent/'source-manifest.json'
    original = json.loads(official_manifest.read_text())
    official_sources = list((UPSTREAM/'src/block_context').glob('*.py'))
    for path in official_sources:
        if sha(path) != original['files'][str(path.relative_to(UPSTREAM))]['sha256']:
            raise RuntimeError('Official Concord runtime source hash changed: ' + str(path))
    if Path(sys.modules['block_context.runtime'].__file__).resolve().parent != (UPSTREAM/'src/block_context').resolve():
        raise RuntimeError('A different Concord runtime is imported')
    sources = [Path(__file__), Path(__file__).with_name('test_core.py'), Path(__file__).with_name('core.py'),
               ROOT/'experiments/concord_view_graph/core.py', ROOT/'experiments/concord_view_graph/backends.py',
               official_manifest, *official_sources]
    hashes = {str(path): sha(path) for path in sources}
    output.mkdir(parents=True, exist_ok=False)
    save(output/'protocol.json', {'official_commit': original['commit'], 'source_sha256': hashes,
        'constructed_cases': CASES, 'model_calls': 0, 'new_paid_tokens': 0,
        'scope': 'Constructed contract fixtures only; exact full-query materialization is a common adapter for every official Concord arm.',
        'common_block_and_file_carrier': 'Every query text, including empty text, is encoded as one JSON string; official immutable block and read_file content are decoded by the common adapter before comparison. No model prompt equivalence is asserted.'})
    results = []
    try:
        for backend_kind in ('files', 'sqlite'):
            for case in CASES:
                results.append(run_case(output/'fixtures'/backend_kind/case[0], backend_kind, case))
        for name, expected in hashes.items():
            if sha(Path(name)) != expected:
                raise RuntimeError('Source changed during temporal contract probe: '+name)
        rows = [row for trial in results for row in trial['steps']]
        summary = {'status': 'passed', 'constructed_cases': len(CASES), 'backends': 2,
            'case_backend_combinations': len(results), 'post_update_comparisons': len(rows),
            'strong_baseline_equal': sum(row['strong_baseline_equal'] for row in rows),
            'candidate_correctness_advantage_over_strong_baseline': False,
            'official_mutable_original_states': dict(Counter(row['official_mutable_original_block']['state'] for row in rows)),
            'model_calls': 0, 'new_paid_tokens': 0, 'token_savings': None, 'task_accuracy': None,
            'interpretation': 'All linked historical/current results equal official immutable history plus a fresh current read. Explicit linking is an interface/contract, not demonstrated correctness or token advantage over this strong baseline.',
            'limitations': ['Constructed mechanism fixtures, not independently graded agent tasks.',
                'File snapshots require a quiescent boundary and do not provide an atomic concurrent filesystem snapshot.',
                'Complete current-query materialization is a declared common adapter, not automatic query refresh supplied by official Concord.',
                'Discovery and local reevaluation costs remain recorded; no token or runtime saving inferred.']}
        save(output/'results.json', results)
        save(output/'summary.json', summary)
        save(output/'source-validation.json', {'all_source_hashes_rechecked': True, 'source_sha256': hashes})
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except Exception as exc:
        save(output/'failure.json', {'type': type(exc).__name__, 'error': str(exc), 'completed': results})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'runs/concord-temporal-contract-20261026')
    run(parser.parse_args().output.resolve())
