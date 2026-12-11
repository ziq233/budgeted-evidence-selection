"""Compare complete-query maintenance against a minimal dependency cache.

No model calls. Native cases preserve old projection-boundary query demands and
document states, but use a SQLite record adapter; this is not native end-to-end
latency. Historical restoration is a constructed mutation, not a natural edit.
All arms pay their own initialization, journal installation, SQL writes and
discovery. Independent result assertions and fixture creation are untimed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from experiments.concord_view_graph.backends import SQLiteSnapshotBackend
from experiments.concord_view_graph.core import Engine
from experiments.concord_view_graph.probe import (
    apply_changes, canonical, direct, initialize_storage, make_changes, save, workload)
from experiments.concord_view_graph.sqlite_journal import SQLiteJournalBackend, install_journal
from experiments.concord_view_graph.native import query_contract
from experiments.concord_query_refresh.views import HotpotViews
from qa_agent.adapters.hotpot import HotpotAdapter

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'runs/concord-query-refresh-closed-20261024'
ARMS = ('polling-simple', 'journal-simple', 'polling-incremental-flat',
        'journal-affected-full', 'journal-incremental-flat', 'journal-incremental-tree')
REPEATS = 7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class SimpleCache:
    """Full affected-query refresh with no partition cache or derived DAG.

    This matches the benchmark's complete-result API. All domain membership is
    observed, including nonmatches, and listing ignores content-only changes.
    The immutable backend snapshot gives the same source contract as Engine.
    """
    def __init__(self, backend):
        self.backend = backend
        self.snapshot = backend.snapshot()
        self.queries = {}
        self.outputs = {}
        self.counters = Counter()

    def register_query(self, query):
        if query.query_id in self.queries:
            raise ValueError('Duplicate query identifier')
        self.queries[query.query_id] = query
        self.outputs[query.query_id] = self._evaluate(query)

    def _evaluate(self, query):
        self.counters['complete_query_evaluations'] += 1
        return direct(query, self.snapshot.records)

    def refresh(self):
        new = self.backend.snapshot()
        old = self.snapshot
        if new.revision < old.revision or (new.revision == old.revision and new.records != old.records):
            raise ValueError('Snapshot revision contract broken')
        changed = {key for key in old.records.keys() | new.records.keys()
                   if old.records.get(key) != new.records.get(key)}
        self.snapshot = new
        for query_id, query in self.queries.items():
            affected = any((not query.prefix or key == query.prefix or key.startswith(query.prefix + '/'))
                and (not query.membership_only or ((key in old.records) != (key in new.records)))
                for key in changed)
            if affected:
                self.outputs[query_id] = self._evaluate(query)

    def result(self, query_id):
        return self.outputs[query_id]


def records(folder):
    return {'corpus/original/' + p.name: p.read_text()
            for p in sorted((folder / 'corpus/original').glob('*.json'))}


def source_manifest():
    selected = [Path(__file__), Path(__file__).with_name('__init__.py')]
    selected += list((ROOT / 'experiments/concord_view_graph').glob('*.py'))
    selected += [ROOT / 'experiments/concord_query_refresh/views.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in selected}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    original = json.loads((PARENT / 'protocol.json').read_text())
    source_hashes = {str((PARENT / 'protocol.json').relative_to(ROOT)): sha(PARENT / 'protocol.json')}
    cases = []
    oracle_count = 0
    oracle_started = time.perf_counter()
    for trial in original['trials']:
        if trial['mode'] != 'incremental':
            continue
        path = PARENT / 'trials' / trial['id'] / 'projection.jsonl'
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
        projections = [json.loads(s) for s in path.read_text().splitlines()]
        states = {}
        oracles = {}
        for state in ('pristine', 'mutated'):
            folder = PARENT / 'fixtures' / trial['task'] / state
            states[state] = records(folder)
            for path in sorted((folder / 'corpus/original').glob('*.json')):
                source_hashes[str(path.relative_to(ROOT))] = sha(path)
            oracles[state] = HotpotViews(HotpotAdapter(folder))
        first_state = 'pristine' if projections[0]['restored'] else 'mutated'
        current = states[first_state]
        specs, steps = {}, []
        for projection in projections:
            state = 'pristine' if projection['restored'] else 'mutated'
            following = states[state]
            updates = {k: following.get(k) for k in current.keys() | following.keys()
                       if current.get(k) != following.get(k)}
            expected = {}
            for view in projection['views']:
                name, args = view['name'], view['args']
                query_id = digest([name, args])
                specs[query_id] = {'name': name, 'arguments': args}
                official = oracles[state].evaluate(name, args)
                if official != view['content']:
                    raise AssertionError('Historical view does not match original tool oracle')
                query = query_contract(name, args, query_id)
                if direct(query, following) != official:
                    raise AssertionError('Partition operator differs from original tool oracle')
                expected[query_id] = official
                oracle_count += 1
            steps.append({'updates': updates, 'demand': list(expected), 'expected': expected})
            current = following
        cases.append({'id': trial['id'], 'kind': 'recorded-projection',
            'task': trial['task'], 'condition': trial['condition'],
            'initial': states[first_state], 'initial_queries': [], 'queries': specs, 'steps': steps})
    if len(cases) != 16:
        raise AssertionError('Expected every historical incremental trial')
    initial, queries, _unused_derived = workload()
    current = dict(initial)
    steps = []
    for change in make_changes(initial):
        for key, value in change['updates'].items():
            if value is None:
                del current[key]
            else:
                current[key] = value
        expected = {q.query_id: direct(q, current) for q in queries}
        steps.append({'updates': change['updates'], 'demand': list(expected), 'expected': expected})
    cases.append({'id': 'constructed-original-288', 'kind': 'constructed-mechanism',
        'initial': initial, 'initial_queries': [q.query_id for q in queries],
        'queries': {}, 'steps': steps})
    schedule = []
    for repeat in range(REPEATS):
        order = list(ARMS[repeat % len(ARMS):] + ARMS[:repeat % len(ARMS)])
        if repeat % 2:
            order.reverse()
        for arm in order:
            schedule.append({'repeat': repeat + 1, 'arm': arm})
    protocol = {
        'schema': 'concord-incremental-complete-local-cost-v1',
        'parent': str(PARENT), 'arms': ARMS, 'repeats': REPEATS, 'schedule': schedule,
        'source_hashes': source_manifest(), 'input_hashes': source_hashes,
        'model_calls': 0, 'new_provider_tokens': 0, 'answer_labels_loaded_into_workload': False,
        'metric': 'sum installation + engine initialization + query registration + updates writes + snapshot discovery + refresh + materialization; not end-to-end agent latency',
        'excluded': ['fixture database creation shared by all arms', 'source extraction and independent oracle', 'process startup and module import', 'result serialization and correctness assertions'],
        'strong_baseline': 'Minimal full affected-query cache using the identical journal or polling discovery backend; no custom tree, partition cache, or extra summary work',
        'gate': 'Native projection aggregate must save at least 10% median complete local cost vs journal-simple, positive in at least 6/7 interleaved repeats. Passing is only a local feasibility signal, not paper novelty or E2E proof.',
        'limitations': ['4 previously used tasks, no independent new task accuracy.',
                       'Artificial restoration in old trials, not a natural update population.',
                       'SQLite projection-boundary port omits original tool execution and native metadata projection overhead.',
                       'Original 288-record fixture is a constructed mechanism check, not natural task evidence.',
                       'Host OS file cache is warm/uncontrolled; each worker process/database is distinct.',
                       'The core still copies and diffs full in-memory snapshots.'],
        'oracle_original_tool_checks': oracle_count,
        'extraction_and_oracle_seconds': time.perf_counter() - oracle_started,
        'python': sys.version, 'platform': platform.platform(),
    }
    save(output / 'workload.json', cases)
    protocol['workload_sha256'] = sha(output / 'workload.json')
    save(output / 'protocol.json', protocol)
    return protocol


def verify(protocol, output):
    for group in ('source_hashes', 'input_hashes'):
        for name, expected in protocol[group].items():
            if sha(ROOT / name) != expected:
                raise RuntimeError('Frozen source or input changed: ' + name)
    if sha(output / 'workload.json') != protocol['workload_sha256']:
        raise RuntimeError('Frozen workload changed')


def worker(output, repeat, arm):
    protocol = json.loads((output / 'protocol.json').read_text())
    verify(protocol, output)
    cases = json.loads((output / 'workload.json').read_text())
    target = output / f'r{repeat:02d}--{arm}'
    target.mkdir(exist_ok=False)
    results = []
    for case in cases:
        location = initialize_storage(target / case['id'], 'sqlite', case['initial'])
        # Query function construction is shared, measured and included.
        phase = Counter()
        began = time.perf_counter()
        if arm.startswith('journal-'):
            install_journal(location)
        phase['installation_seconds'] = time.perf_counter() - began
        began = time.perf_counter()
        if case['kind'] == 'recorded-projection':
            queries = {qid: query_contract(s['name'], s['arguments'], qid)
                       for qid, s in case['queries'].items()}
        else:
            queries = {q.query_id: q for q in workload()[1]}
        backend = SQLiteJournalBackend(location) if arm.startswith('journal-') else SQLiteSnapshotBackend(location)
        if arm.endswith('-simple'):
            engine = SimpleCache(backend)
        else:
            engine = Engine(backend, mode='affected_full' if arm == 'journal-affected-full' else 'incremental',
                            dispatcher='tree' if arm.endswith('-tree') else 'flat')
        registered = set()
        for qid in case['initial_queries']:
            engine.register_query(queries[qid])
            registered.add(qid)
        phase['initialization_seconds'] = time.perf_counter() - began
        query_checks = 0
        oracle_seconds = 0.0
        all_hashes = []
        for step in case['steps']:
            began = time.perf_counter()
            if step['updates']:
                apply_changes(location, 'sqlite', step['updates'])
            phase['writer_seconds'] += time.perf_counter() - began
            began = time.perf_counter()
            engine.refresh()
            for qid in step['demand']:
                if qid not in registered:
                    engine.register_query(queries[qid])
                    registered.add(qid)
            actual = {qid: engine.result(qid) if isinstance(engine, SimpleCache)
                      else engine.read(qid).content for qid in step['demand']}
            phase['maintenance_seconds'] += time.perf_counter() - began
            audit_started = time.perf_counter()
            if actual != step['expected']:
                raise AssertionError('Complete query differs from frozen oracle: ' + case['id'])
            all_hashes.append(digest(actual))
            query_checks += len(actual)
            oracle_seconds += time.perf_counter() - audit_started
        results.append({'case': case['id'], 'kind': case['kind'], 'arm': arm, 'repeat': repeat,
            'full_local_seconds': sum(phase.values()), 'phases': dict(phase),
            'oracle_seconds_excluded': oracle_seconds, 'exact_query_checks': query_checks,
            'output_digest': digest(all_hashes), 'discovery': dict(backend.counters),
            'engine': dict(engine.counters), 'database_bytes': location.stat().st_size,
            'initial_records': len(case['initial']), 'distinct_queries': len(queries),
            'boundaries': len(case['steps']), 'update_boundaries': sum(bool(s['updates']) for s in case['steps'])})
    verify(protocol, output)
    save(target / 'result.json', results)
    print(json.dumps({'status': 'passed', 'arm': arm, 'repeat': repeat,
                      'cases': len(results), 'seconds': sum(r['full_local_seconds'] for r in results)}), flush=True)


def summarize(output, protocol):
    rows = []
    for item in protocol['schedule']:
        path = output / f"r{item['repeat']:02d}--{item['arm']}" / 'result.json'
        rows.extend(json.loads(path.read_text()))
    digests = {}
    for row in rows:
        previous = digests.setdefault(row['case'], row['output_digest'])
        if previous != row['output_digest']:
            raise AssertionError('Arms have different exact outputs')
    aggregated = {}
    for kind in ('recorded-projection', 'constructed-mechanism'):
        by_arm = {}
        totals = {}
        for arm in ARMS:
            series = [sum(r['full_local_seconds'] for r in rows
                          if r['kind'] == kind and r['arm'] == arm and r['repeat'] == repeat)
                      for repeat in range(1, REPEATS + 1)]
            totals[arm] = series
        baseline = totals['journal-simple']
        for arm, series in totals.items():
            savings = [1 - candidate / base for candidate, base in zip(series, baseline)]
            by_arm[arm] = {'repeat_seconds': series, 'median_seconds': statistics.median(series),
                'min_seconds': min(series), 'max_seconds': max(series),
                'paired_savings_vs_journal_simple': savings,
                'median_paired_saving': statistics.median(savings),
                'positive_repeats': sum(s > 0 for s in savings)}
        aggregated[kind] = by_arm
    native = aggregated['recorded-projection']
    gate = {arm: native[arm]['median_paired_saving'] >= .10 and native[arm]['positive_repeats'] >= 6
            for arm in ('journal-incremental-flat', 'journal-incremental-tree')}
    summary = {'status': 'passed', 'model_calls': 0, 'new_provider_tokens': 0,
        'exact_query_checks_all_timing_repeats': sum(r['exact_query_checks'] for r in rows),
        'unique_cases': len(digests), 'timed_case_runs': len(rows),
        'aggregate': aggregated, 'gate': gate,
        'scope': protocol['metric'], 'limitations': protocol['limitations']}
    verify(protocol, output)
    save(output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def run(output):
    protocol = prepare(output)
    for item in protocol['schedule']:
        subprocess.run([sys.executable, '-B', '-m', 'experiments.concord_incremental_cost_20261029.probe',
            '--output', str(output), '--worker', '--repeat', str(item['repeat']), '--arm', item['arm']],
            cwd=ROOT, check=True)
    summarize(output, protocol)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--repeat', type=int)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.worker:
        worker(args.output.resolve(), args.repeat, args.arm)
    else:
        run(args.output.resolve())
