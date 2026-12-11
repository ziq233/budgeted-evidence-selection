"""Executed source-version versus result-version derived-state ablation.

Both policies receive identical current query values and the same explicit DAG.
Every derived node is requested after each boundary, isolating propagation by
result equality from demand selection. Reducers are deterministic local Python
functions, not LLM outputs; callback counts are not token or model-cost savings.
The complete snapshot/query-maintenance cost is shared and reported separately.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from .backends import MemorySnapshotBackend
from .core import Engine
from .probe import SEED, canonical, direct, in_scope, make_changes, save, workload


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Calls:
    """Count and record actual reducer executions, including initialization."""
    def __init__(self, arm):
        self.arm = arm
        self.step = 'initialization'
        self.rows = []

    def wrapped(self, node_id, reducer):
        def call(inputs):
            started = time.perf_counter()
            value = reducer(inputs)
            if not isinstance(value, str):
                raise TypeError('Derived reducer did not return text')
            self.rows.append({'arm': self.arm, 'step': self.step, 'node_id': node_id,
                'input_sha256': digest(inputs), 'output_sha256': digest(value),
                'seconds': time.perf_counter() - started})
            return value
        return call

    def counts(self):
        initialization = sum(row['step'] == 'initialization' for row in self.rows)
        return {'actual_reducer_calls_including_initialization': len(self.rows),
                'initialization_reducer_calls': initialization,
                'maintenance_reducer_calls': len(self.rows) - initialization,
                'per_node_calls': dict(sorted(Counter(row['node_id'] for row in self.rows).items())),
                'reducer_seconds': sum(row['seconds'] for row in self.rows)}


class SourceRevisionDerived:
    """Independent conservative baseline with actual cached derived values.

    A query's dependency revision changes whenever its scoped source signature
    changes, even when the query output is equal. That revision propagates
    through the declared graph regardless of equality of intermediate outputs.
    No benchmark answer or future update enters the policy.
    """
    def __init__(self, queries, records, query_values, calls):
        self.queries = queries
        self.calls = calls
        self.signatures = {query.query_id: self.signature(query, records) for query in queries}
        self.revisions = {query.query_id: 1 for query in queries}
        self.values = dict(query_values)
        self.nodes = {}
        self.parent_revisions = {}

    @staticmethod
    def signature(query, records):
        return tuple((key, '' if query.membership_only else value)
                     for key, value in sorted(records.items()) if in_scope(key, query.prefix))

    def register(self, node_id, inputs, reducer):
        if node_id in self.values or any(parent not in self.values for parent in inputs):
            raise ValueError('Derived graph must have unique IDs and preceding parents')
        callback = self.calls.wrapped(node_id, reducer)
        self.values[node_id] = callback(tuple(self.values[parent] for parent in inputs))
        self.revisions[node_id] = 1
        self.parent_revisions[node_id] = tuple(self.revisions[parent] for parent in inputs)
        self.nodes[node_id] = (inputs, callback)

    def refresh(self, records, query_values):
        for query in self.queries:
            signature = self.signature(query, records)
            if signature != self.signatures[query.query_id]:
                self.revisions[query.query_id] += 1
            self.signatures[query.query_id] = signature
            self.values[query.query_id] = query_values[query.query_id]
        for node_id, (inputs, callback) in self.nodes.items():
            revisions = tuple(self.revisions[parent] for parent in inputs)
            if revisions != self.parent_revisions[node_id]:
                self.values[node_id] = callback(tuple(self.values[parent] for parent in inputs))
                self.revisions[node_id] += 1
                self.parent_revisions[node_id] = revisions


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    initial, queries, derived = workload()
    changes = make_changes(initial)
    source_paths = [Path(__file__).parent / name for name in (
        '__init__.py', 'core.py', 'backends.py', 'probe.py', 'derived_probe.py')]
    source_hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in source_paths}
    save(output / 'protocol.json', {
        'schema': 'concord-view-graph-derived-ablation-v1', 'seed': SEED,
        'initial_records': len(initial), 'queries': len(queries), 'derived_nodes': len(derived),
        'initial_sha256': digest(initial), 'updates': changes, 'source_hashes': source_hashes,
        'source_policy': 'Reexecute a derived node when any declared parent source-dependency revision changes; propagate the revision even if output is equal.',
        'result_policy': 'Reexecute when an ensured parent result revision changes; identical output stops downstream propagation.',
        'demand_policy': 'All explicit derived nodes requested after every update; no selective-demand advantage is counted.',
        'cost_scope': 'Actual local reducer invocations including initialization. Query maintenance and snapshot scans are identical shared work and reported separately; reference oracle work is excluded from policy reducer counters.',
        'interpretation': 'Constructed deterministic mechanism ablation. Explicit program dependencies, not inferred semantic reasoning. No model calls and no token-saving claim.'})
    started = time.perf_counter()
    backend = MemorySnapshotBackend(initial)
    engine = Engine(backend, mode='incremental', dispatcher='tree')
    for query in queries:
        engine.register_query(query)
    initial_query_counts = dict(engine.counters)
    query_values = {query.query_id: engine.read(query.query_id).content for query in queries}
    source_calls, result_calls = Calls('source_revision'), Calls('result_revision')
    baseline = SourceRevisionDerived(queries, initial, query_values, source_calls)
    for node_id, inputs, reducer in derived:
        baseline.register(node_id, inputs, reducer)
        engine.register_derived(node_id, inputs, result_calls.wrapped(node_id, reducer))
        assert baseline.values[node_id] == engine.read(node_id).content
    boundaries = []
    verified_query_outputs = verified_derived_outputs = 0
    current = dict(initial)
    all_outputs_digest = hashlib.sha256()
    for change in changes:
        source_calls.step = result_calls.step = change['step']
        for key, value in change['updates'].items():
            if value is None:
                del current[key]
            else:
                current[key] = value
        backend.records = dict(current)
        source_before, result_before = len(source_calls.rows), len(result_calls.rows)
        query_metrics = engine.refresh()
        query_values = {query.query_id: engine.read(query.query_id).content for query in queries}
        baseline.refresh(current, query_values)
        expected = {}
        for query in queries:
            expected[query.query_id] = direct(query, current)
            assert query_values[query.query_id] == expected[query.query_id]
            verified_query_outputs += 1
        for node_id, inputs, reducer in derived:
            expected[node_id] = reducer(tuple(expected[parent] for parent in inputs))
            result = engine.ensure(node_id)
            assert baseline.values[node_id] == expected[node_id], ('source', change['step'], node_id)
            assert result.content == expected[node_id], ('result', change['step'], node_id)
            verified_derived_outputs += 2
        all_outputs_digest.update(canonical(expected).encode())
        boundaries.append({'step': change['step'], 'kind': change['kind'],
            'snapshot_revision': engine.snapshot.revision,
            'source_actual_calls': len(source_calls.rows) - source_before,
            'result_actual_calls': len(result_calls.rows) - result_before,
            'query_maintenance_metrics': query_metrics,
            'complete_output_sha256': digest(expected)})
    for name, expected_hash in source_hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError('Experiment implementation changed during the run')
    source_counts, result_counts = source_calls.counts(), result_calls.counts()
    assert sum(row['source_actual_calls'] for row in boundaries) == source_counts['maintenance_reducer_calls']
    assert sum(row['result_actual_calls'] for row in boundaries) == result_counts['maintenance_reducer_calls']
    summary = {'status': 'completed', 'all_results_identical': True,
        'model_calls': 0, 'provider_tokens': 0,
        'source_revision': source_counts, 'result_revision': result_counts,
        'shared_query_initialization_counts': initial_query_counts,
        'shared_query_maintenance_counts': {
            key: sum(row['query_maintenance_metrics'].get(key, 0) for row in boundaries)
            for key in set().union(*(row['query_maintenance_metrics'] for row in boundaries))},
        'shared_backend_counts': dict(backend.counters),
        'verified_query_outputs': verified_query_outputs,
        'verified_derived_outputs': verified_derived_outputs,
        'result_digest': all_outputs_digest.hexdigest(),
        'experiment_elapsed_seconds_including_oracle_and_both_policies': time.perf_counter() - started,
        'limitations': ['Deterministic local reducers only; counts are not model requests or token savings.',
                       'Same constructed workload and update schedule as the mechanism probe, not independent task samples.',
                       'Source baseline runs actual reducers, but conservative propagation is an explicit ablation, not an executed stock Concord feature.',
                       'All derived nodes demanded; this experiment isolates result-sensitive propagation, not lazy demand selection.',
                       'Snapshots still scan the complete domain; the shared backend cost is included separately.']}
    save(output / 'summary.json', summary)
    save(output / 'boundaries.json', boundaries)
    save(output / 'actual-reducer-calls.json', source_calls.rows + result_calls.rows)
    print(json.dumps({'status': 'completed', 'source_revision': source_counts,
                      'result_revision': result_counts,
                      'verified_query_outputs': verified_query_outputs,
                      'verified_derived_outputs': verified_derived_outputs}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output.resolve())
