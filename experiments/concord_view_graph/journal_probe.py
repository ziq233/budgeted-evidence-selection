"""Compare polling and transactional journal discovery on the same snapshots.

Both arms use the identical incremental query engine and explicit derived graph.
This isolates discovery, with startup table loading included. Row/text counters
measure resource payloads returned to Python, not physical disk I/O or tokens.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .backends import SQLiteSnapshotBackend
from .core import Engine
from .probe import workload, make_changes, initialize_storage, apply_changes, direct, save, canonical
from .sqlite_journal import SQLiteJournalBackend, install_journal


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    initial, queries, derived = workload()
    changes = make_changes(initial)
    names = ('__init__.py', 'core.py', 'backends.py', 'probe.py', 'sqlite_journal.py', 'journal_probe.py')
    hashes = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in names}
    save(output / 'protocol.json', {'schema': 'concord-view-journal-discovery-v1',
        'initial_records': len(initial), 'updates': changes, 'source_hashes': hashes,
        'same_engine': 'incremental/tree', 'initialization_included': True, 'model_calls': 0,
        'contract': 'Trusted trigger schema/log; writes through ordinary SQLite SQL from independent connections. No arbitrary log tampering, secondary UNIQUE constraints, or automatic journal pruning.',
        'metric_scope': 'Resource rows/events and UTF-8 key/content payload returned to Python; excludes metadata payload and physical SQLite disk pages. Timing includes metadata checks.',
        'initial_sha256': hashlib.sha256(canonical(initial).encode()).hexdigest()})
    locations = {mode: initialize_storage(output / mode, 'sqlite', initial)
                 for mode in ('polling', 'journal')}
    started = time.perf_counter()
    install_journal(locations['journal'])
    installation_seconds = time.perf_counter() - started
    backends = {'polling': SQLiteSnapshotBackend(locations['polling']),
                'journal': SQLiteJournalBackend(locations['journal'])}
    write_seconds = dict.fromkeys(backends, 0.0)
    maintenance_seconds = dict.fromkeys(backends, 0.0)
    engines, initialization = {}, {}
    for mode, backend in backends.items():
        started = time.perf_counter()
        engine = Engine(backend)
        for query in queries:
            engine.register_query(query)
        for node_id, inputs, reducer in derived:
            engine.register_derived(node_id, inputs, reducer)
        engines[mode] = engine
        initialization[mode] = time.perf_counter() - started
    current = dict(initial)
    checks = 0
    snapshot_checks = 0
    for change in changes:
        for mode, location in locations.items():
            started = time.perf_counter()
            apply_changes(location, 'sqlite', change['updates'])
            write_seconds[mode] += time.perf_counter() - started
        for key, value in change['updates'].items():
            if value is None:
                del current[key]
            else:
                current[key] = value
        expected = {query.query_id: direct(query, current) for query in queries}
        for node_id, inputs, reducer in derived:
            expected[node_id] = reducer(tuple(expected[key] for key in inputs))
        for mode, engine in engines.items():
            started = time.perf_counter()
            engine.refresh()
            assert dict(engine.snapshot.records) == current, (mode, change['step'])
            snapshot_checks += 1
            for node_id, value in expected.items():
                assert engine.ensure(node_id).content == value, (mode, change['step'], node_id)
                checks += 1
            maintenance_seconds[mode] += time.perf_counter() - started
    rows = {mode: {'discovery': dict(backends[mode].counters),
                   'engine': dict(engine.counters), 'initialization_seconds': initialization[mode],
                   'journal_installation_seconds': installation_seconds if mode == 'journal' else 0,
                   'writer_seconds': write_seconds[mode],
                   'maintenance_seconds_including_equality_assertions': maintenance_seconds[mode],
                   'database_bytes_at_end': locations[mode].stat().st_size}
            for mode, engine in engines.items()}
    for name, digest in hashes.items():
        if hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Implementation changed while running discovery comparison')
    summary = {'status': 'passed', 'exact_snapshot_checks': snapshot_checks,
               'exact_output_checks': checks, 'model_calls': 0, 'provider_tokens': 0,
               'rows': rows, 'all_initial_loading_included': True,
               'limitations': ['Constructed updates, not a natural task distribution.',
                               'Trusted trigger/log schema is a required adapter contract.',
                               'The core still copies and diffs the entire in-memory snapshot.',
                               'Resource payload counters exclude SQL metadata and physical I/O.']}
    save(output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output.resolve())
