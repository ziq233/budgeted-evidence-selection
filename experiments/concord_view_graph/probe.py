"""Independent exact-result and work-count experiment; no model calls.

Workloads are constructed mechanism tests, not a task-accuracy benchmark or a
claim about natural change frequencies. All strategies pay snapshot discovery.
An independent direct evaluator is compared after every update, including empty
results, membership changes, ordered limits and result-preserving source edits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import time
from contextlib import closing

from .backends import FileSnapshotBackend, SQLiteSnapshotBackend
from .core import Engine, PartitionQuery


SEED = 20261026


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def save(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write('\n')


def in_scope(key, prefix):
    return not prefix or key == prefix or key.startswith(prefix + '/')


def joined(parts):
    return '\n'.join(parts.values()) or 'No matches.'


def open_item(key, value):
    return key if 'status: open' in value else None


def rare_item(key, value):
    return key if 'flag: rare' in value else None


def score_item(key, value):
    match = re.search(r'score: (\d+)', value)
    if match is None:
        raise ValueError('Missing score field in constructed score workload')
    return canonical([int(match.group(1)), key])


def top_three(parts):
    values = [json.loads(v) for v in parts.values()]
    return canonical(sorted(values, key=lambda v: (-v[0], v[1]))[:3])


def member(key, value):
    if value:
        raise AssertionError('Membership evaluator received contents')
    return key


def count_result(inputs):
    return str(0 if inputs[0] == 'No matches.' else len(inputs[0].splitlines()))


def parity_result(inputs):
    return 'even' if int(inputs[0]) % 2 == 0 else 'odd'


def combine_result(inputs):
    return canonical(inputs)


def workload(groups=12, per_group=24):
    records = {}
    for group in range(groups):
        for item in range(per_group):
            suffix = 'html' if item % 3 == 0 else 'md'
            key = f'collections/{group:02d}/item_{item:03d}.{suffix}'
            body = f'status: {"open" if item % 4 == 0 else "closed"}\nscore: {item}\nnotes: original\n'
            records[key] = '<article>\n' + body + '</article>\n' if suffix == 'html' else body
    queries, derived = [], []
    for group in range(groups):
        prefix = f'collections/{group:02d}'
        for kind, evaluator, reducer, membership_only in (
                ('open', open_item, joined, False),
                ('members', member, joined, True),
                ('top', score_item, top_three, False)):
            queries.append(PartitionQuery(f'{kind}-{group}', prefix, evaluator,
                                          reducer, membership_only=membership_only))
        derived.extend([
            (f'count-{group}', (f'open-{group}',), count_result),
            (f'parity-{group}', (f'count-{group}',), parity_result),
            (f'combined-{group}', (f'parity-{group}', f'top-{group}'), combine_result),
        ])
    queries.extend([
        PartitionQuery('global-rare', '', rare_item, joined),
        PartitionQuery('global-top', '', score_item, top_three),
    ])
    return records, queries, derived


def direct(query, records):
    parts = {}
    for key, value in sorted(records.items()):
        if in_scope(key, query.prefix):
            part = query.evaluator(key, '' if query.membership_only else value)
            if part is not None:
                parts[key] = part
    return query.reducer(parts)


def make_changes(initial, count=72):
    rng = random.Random(SEED)
    current = dict(initial)
    changes = []
    originals = sorted(initial)
    # Include stable boundaries and repeated modifications; operations never use
    # an answer label or an observed method score.
    for step in range(count):
        key = rng.choice(originals)
        kind = step % 8
        update = {}
        if kind == 0:
            update[key] = re.sub(r'notes: [^\n]*', f'notes: revision {step}', current[key])
        elif kind == 1:
            update[key] = current[key].replace('status: closed', 'status: open')
        elif kind == 2:
            update[key] = re.sub(r'score: \d+', f'score: {100 + step}', current[key])
        elif kind == 3:
            added = f'collections/{step % 12:02d}/extra_{step:03d}.md'
            update[added] = f'status: open\nscore: {step}\nflag: rare\n'
        elif kind == 4:
            candidates = sorted(k for k in current if '/extra_' in k)
            if not candidates:
                raise AssertionError('Constructed removal requires a prior addition')
            update[candidates[0]] = None
        elif kind == 5:
            update[key] = current[key].replace('status: open', 'status: closed')
        elif kind == 6:
            # No-op boundary is intentional, not a failure fallback.
            pass
        else:
            for other in rng.sample(originals, 3):
                update[other] = current[other] + f'notes: batch {step}\n'
        for changed, value in update.items():
            if value is None:
                del current[changed]
            else:
                current[changed] = value
        changes.append({'step': step, 'kind': kind, 'updates': update})
    return changes


def initialize_storage(folder, backend_name, records):
    folder.mkdir(parents=True, exist_ok=False)
    if backend_name == 'files':
        domain = folder / 'resources'
        domain.mkdir()
        for key, value in records.items():
            path = domain / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
        return domain
    database = folder / 'resources.sqlite3'
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute('CREATE TABLE resource_records (resource_key TEXT PRIMARY KEY, content TEXT NOT NULL)')
        connection.executemany('INSERT INTO resource_records VALUES (?, ?)', sorted(records.items()))
    return database


def apply_changes(location, backend_name, updates):
    if backend_name == 'files':
        for key, value in updates.items():
            path = location / key
            if value is None:
                # Only experiment-created fixture members are removed.
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)
    else:
        with closing(sqlite3.connect(location)) as connection, connection:
            for key, value in updates.items():
                if value is None:
                    connection.execute('DELETE FROM resource_records WHERE resource_key = ?', (key,))
                else:
                    connection.execute('INSERT INTO resource_records VALUES (?, ?) '
                                       'ON CONFLICT(resource_key) DO UPDATE SET content=excluded.content', (key, value))


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    initial, queries, derived = workload()
    changes = make_changes(initial)
    source_paths = [Path(__file__).parent / name
                    for name in ('__init__.py', 'core.py', 'backends.py', 'probe.py')]
    source_hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    save(output / 'protocol.json', {
        'schema': 'concord-view-graph-mechanism-v1', 'seed': SEED,
        'initial_records': len(initial), 'queries': len(queries), 'derived_nodes': len(derived),
        'updates': changes, 'initial_sha256': hashlib.sha256(canonical(initial).encode()).hexdigest(),
        'source_hashes': source_hashes, 'model_calls': 0,
        'interpretation': 'Constructed deterministic mechanism experiment; not model accuracy, token savings or a natural update distribution.',
        'file_snapshot_contract': 'Quiescent fixture updates between refreshes; double collection does not prove an atomic snapshot against arbitrary concurrent writers.',
        'sqlite_snapshot_contract': 'One read transaction per snapshot; operators apply to generic record values, not arbitrary SQL.',
        'modes': ['full/flat', 'affected_full/flat', 'incremental/flat', 'incremental/tree'],
    })
    rows = []
    for backend_name in ('files', 'sqlite'):
        for mode, dispatcher in (('full', 'flat'), ('affected_full', 'flat'),
                                 ('incremental', 'flat'), ('incremental', 'tree')):
            tag = f'{backend_name}--{mode}--{dispatcher}'
            location = initialize_storage(output / tag, backend_name, initial)
            backend = FileSnapshotBackend(location) if backend_name == 'files' else SQLiteSnapshotBackend(location)
            started = time.perf_counter()
            engine = Engine(backend, mode=mode, dispatcher=dispatcher)
            for query in queries:
                engine.register_query(query)
            for node_id, inputs, reducer in derived:
                engine.register_derived(node_id, inputs, reducer)
            initialization_seconds = time.perf_counter() - started
            initial_counts = dict(engine.counters)
            current = dict(initial)
            source_driven_rebuilds = 0
            result_driven_rebuilds = 0
            verified = 0
            result_digest = hashlib.sha256()
            for change in changes:
                previous_records = dict(current)
                apply_changes(location, backend_name, change['updates'])
                for key, value in change['updates'].items():
                    if value is None:
                        del current[key]
                    else:
                        current[key] = value
                engine.refresh()
                expected = {}
                source_dirty = set()
                for query in queries:
                    before_scope = {k: '' if query.membership_only else v
                                    for k, v in previous_records.items() if in_scope(k, query.prefix)}
                    after_scope = {k: '' if query.membership_only else v
                                   for k, v in current.items() if in_scope(k, query.prefix)}
                    if before_scope != after_scope:
                        source_dirty.add(query.query_id)
                    value = direct(query, current)
                    expected[query.query_id] = value
                    assert engine.ensure(query.query_id).content == value, (tag, change['step'], query.query_id)
                    verified += 1
                reductions_before = engine.counters['reductions']
                for node_id, inputs, reducer in derived:
                    if any(key in source_dirty for key in inputs):
                        source_dirty.add(node_id)
                        source_driven_rebuilds += 1
                    value = reducer(tuple(expected[key] for key in inputs))
                    expected[node_id] = value
                    assert engine.ensure(node_id).content == value, (tag, change['step'], node_id)
                    verified += 1
                result_driven_rebuilds += engine.counters['reductions'] - reductions_before
                result_digest.update(canonical(expected).encode())
            rows.append({'trial': tag, 'backend': backend_name, 'mode': mode, 'dispatcher': dispatcher,
                         'verified_outputs': verified, 'result_digest': result_digest.hexdigest(),
                         'initial_engine_counts': initial_counts, 'total_engine_counts': dict(engine.counters),
                         'backend_counts': dict(backend.counters),
                         'source_revision_derived_rebuilds_after_initialization': source_driven_rebuilds,
                         'result_revision_derived_rebuilds_after_initialization': result_driven_rebuilds,
                         'initialization_seconds': initialization_seconds,
                         'experiment_elapsed_seconds_including_oracle_and_fixture_writes': time.perf_counter() - started})
    assert len({row['result_digest'] for row in rows}) == 1
    for name, digest in source_hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Experiment implementation changed during the run')
    save(output / 'summary.json', {'status': 'completed', 'all_results_identical': True,
                                  'model_calls': 0, 'provider_tokens': 0,
                                  'rows': rows, 'verified_outputs': sum(r['verified_outputs'] for r in rows)})
    print(json.dumps({'status': 'completed', 'rows': rows}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output.resolve())
