"""Official Concord + natural ACM memory-node shadow replay, without model calls.

Frozen recorded tool outputs are supplied at original operation boundaries.
This tests actual local state maintenance and absence/presence of reuse, not new
agent decisions, provider request identity, answer accuracy, or token savings.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'reproductions/concord-migration-contract-20261013/upstream'
sys.path.insert(0, str(UPSTREAM / 'src'))
from block_context.runtime import BlockContextRuntime
from experiments.concord_view_graph.backends import FileSnapshotBackend
from experiments.concord_view_graph.core import Engine, PartitionQuery
from .acm_audit import reconstruct_trace, canonical, digest


def identity_parts(parts):
    if len(parts) != 1:
        raise ValueError('A reconstructed input must have exactly one resource')
    return next(iter(parts.values()))


def play_nodes(nodes, directory, mode):
    """Replay real nodes or an explicitly identified unit-test fixture."""
    directory.mkdir(parents=True, exist_ok=False)
    runtime = BlockContextRuntime(directory)
    backend = FileSnapshotBackend(directory)
    engine = Engine(backend, dispatcher='tree' if mode == 'graph_tree' else 'flat') if mode.startswith('graph_') else None
    cache, registered, records = {}, {}, []
    resolved_nodes, resolved_outputs, declared_dependencies = {}, {}, {}
    counts = Counter()
    for node in nodes:
        content = node['dependency_input_text']
        identity = digest(canonical([node['kind'], content]))
        filename = identity + '.json'
        path = directory / filename
        if path.exists():
            if path.read_text() != content:
                raise AssertionError('Resource identity collision')
        else:
            with path.open('x') as handle:
                handle.write(content)
        if identity not in registered:
            block = runtime.read_file(filename)
            registered[identity] = block.id
        block = runtime.validate_before_use(registered[identity])
        counts['official_validations'] += 1
        if not block.is_valid() or block.content != content:
            raise AssertionError('Official Concord did not retain exact current input')

        def supply(inputs):
            if inputs != (content,):
                raise AssertionError('Recorded output requested with a different input')
            counts['recorded_result_supplier_calls'] += 1
            return node['recorded_output']

        before = counts['recorded_result_supplier_calls']
        if mode == 'official_concord':
            result = supply((block.content,))
        elif mode == 'exact_input_cache':
            if identity not in cache:
                cache[identity] = supply((block.content,))
            result = cache[identity]
        elif engine is not None:
            engine.refresh()
            query_id, derived_id = 'query-' + identity, 'result-' + identity
            parent_ids = node.get('upstream_node_ids', [])
            parent_nodes = tuple(resolved_nodes[p] for p in parent_ids)
            parent_outputs = tuple(resolved_outputs[p] for p in parent_ids)
            if identity not in cache:
                engine.register_query(PartitionQuery(query_id, filename,
                    lambda key, value: value, identity_parts))
                # Capture this original operation's output, not later loop variables.
                expected_inputs, expected_output = (content, *parent_outputs), node['recorded_output']
                def reducer(inputs, expected_inputs=expected_inputs, expected_output=expected_output):
                    if inputs != expected_inputs:
                        raise AssertionError('Archive changed; recorded response cannot be reused as new inference')
                    counts['recorded_result_supplier_calls'] += 1
                    return expected_output
                engine.register_derived(derived_id, (query_id, *parent_nodes), reducer)
                cache[identity] = derived_id
                declared_dependencies[identity] = parent_nodes
                counts['natural_dependency_edges_registered'] += len(parent_nodes)
            elif declared_dependencies[identity] != parent_nodes:
                raise ValueError('Identical dynamic input has a different dependency graph; audit separately')
            result = engine.ensure(derived_id).content
            resolved_nodes[node['node_id']] = derived_id
        else:
            raise ValueError('Unsupported shadow arm: ' + mode)
        if result != node['recorded_output']:
            raise AssertionError('Reuse changes the original tool output; no equivalence claim permitted')
        runtime.create_immutable_block(result)
        resolved_outputs[node['node_id']] = result
        counts['outputs_checked'] += 1
        records.append({'node_id': node['node_id'], 'kind': node['kind'],
                        'input_sha256': digest(content), 'output_sha256': digest(result),
                        'supplier_called': counts['recorded_result_supplier_calls'] != before})
    return {'mode': mode, 'counts': dict(counts), 'nodes': records,
            'engine_work': dict(engine.counters) if engine else None,
            'candidate_file_discovery': dict(backend.counters) if engine else None}


def run(data_directory, output):
    output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((data_directory / 'sample-protocol.json').read_text())
    downloads = [json.loads(x) for x in (data_directory / 'downloads.jsonl').read_text().splitlines()]
    if len(downloads) != len(protocol['selected']):
        raise ValueError('Frozen sample is incomplete')
    sources = list((UPSTREAM / 'src/block_context').glob('*.py')) + [Path(__file__),
        ROOT/'experiments/concord_longflow/acm_audit.py',
        ROOT/'experiments/concord_view_graph/core.py', ROOT/'experiments/concord_view_graph/backends.py']
    hashes = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources}
    official_manifest_path = UPSTREAM.parent/'source-manifest.json'
    official_manifest = json.loads(official_manifest_path.read_text())
    for path in (UPSTREAM/'src/block_context').glob('*.py'):
        expected = official_manifest['files'][str(path.relative_to(UPSTREAM))]['sha256']
        if digest(path.read_bytes()) != expected:
            raise RuntimeError('Official Concord source differs from its frozen manifest')
    manifest = {'source_hashes': hashes, 'upstream_commit': official_manifest['commit'],
        'official_source_manifest_sha256': digest(official_manifest_path.read_bytes()),
        'sample_protocol_sha256': digest((data_directory/'sample-protocol.json').read_bytes()),
        'model_calls': 0, 'baseline': 'Unmodified official BlockContextRuntime plus common reconstructed-input adapter',
        'scope': 'Natural memory-node shadow execution only; not fresh end-to-end agent inference',
        'unknown': ['complete provider requests and settings', 'complete token cost', 'fresh answer accuracy']}
    (output/'protocol.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows = []
    for item in downloads:
        path = data_directory/'raw'/Path(item['remote_path']).name
        if digest(path.read_bytes()) != item['sha256']:
            raise ValueError('Frozen trajectory changed')
        data = json.loads(path.read_text())
        nodes = reconstruct_trace(data)['natural_llm_nodes']
        poisoned = dict(data, correct_answer='WITHHELD-LABEL-CANARY', final_answer='WITHHELD-ANSWER-CANARY')
        if reconstruct_trace(poisoned)['natural_llm_nodes'] != nodes:
            raise AssertionError('A grading label influences reconstructed natural nodes')
        trial = {'trace': path.name, 'original_nodes': len(nodes), 'arms': []}
        for mode in ('official_concord', 'exact_input_cache', 'graph_flat', 'graph_tree'):
            trial['arms'].append(play_nodes(nodes, output/'workspaces'/path.stem/mode, mode))
        baseline = [(x['input_sha256'],x['output_sha256']) for x in trial['arms'][0]['nodes']]
        for arm in trial['arms'][1:]:
            if [(x['input_sha256'],x['output_sha256']) for x in arm['nodes']] != baseline:
                raise AssertionError('Candidate input or output diverged from official-runtime shadow')
        rows.append(trial)
    for path, expected in hashes.items():
        if digest((ROOT/path).read_bytes()) != expected:
            raise RuntimeError('Runtime source changed during replay')
    totals = {}
    for mode in ('official_concord','exact_input_cache','graph_flat','graph_tree'):
        aggregate = Counter()
        for row in rows:
            aggregate.update(next(x['counts'] for x in row['arms'] if x['mode']==mode))
        totals[mode] = dict(aggregate)
    result = {'status': 'passed', 'traces': len(rows), 'arms': totals, 'label_canaries': len(rows),
              'model_calls': 0, 'new_paid_tokens': 0, 'full_cost_tokens': None,
              'token_saving_rate': None, 'new_accuracy': None,
              'rows': rows, 'interpretation': 'Recorded tool-result suppliers are not live provider calls. Equality is conditional shadow equivalence; all recorded summary operation invocations are retained; provider costs remain unknown. Original dependency edges are connected, but no source-update/rebuild event is introduced.'}
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve())
