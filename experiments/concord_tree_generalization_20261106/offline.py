"""Freeze mechanism fixtures, refresh through official Concord, then select.

Every arm consumes identical parsed current documents returned by Concord.
Whole-source JSON documents are the common adapter; neither gold dependencies
nor answers enter it. This is a controlled continuation, not native ConcordBench.
"""
import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

from experiments.concord_migration.transport import canonical
from experiments.concord_tree_synthetic_20261105.screen import BlockContextRuntime, verify_official
from .selection import MODES, project, render_nodes, validate_public

ROOT = Path(__file__).resolve().parents[2]
BUDGETS = (1200, 2400, 4800)
STATES = ('initial', 'parent_changed', 'leaf_changed', 'unrelated_changed')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(canonical(value) + b'\n')


def source_documents(public):
    validate_public(public)
    grouped = defaultdict(list)
    for node in public['nodes']:
        grouped[node['source']].append(node)
    return {source: json.dumps(nodes, ensure_ascii=False, indent=2) + '\n'
            for source, nodes in grouped.items()}


def refreshed_public(initial, updated, folder):
    """A real initial observation followed by an external source mutation."""
    folder.mkdir(parents=True, exist_ok=False)
    initial_docs, updated_docs = source_documents(initial), source_documents(updated)
    if set(initial_docs) != set(updated_docs):
        raise ValueError('This adapter requires stable source membership')
    ids = [n['id'] for n in initial['nodes']]
    if ids != [n['id'] for n in updated['nodes']] or initial['question'] != updated['question']:
        raise ValueError('This experiment holds node identity/order and question fixed')
    runtime = BlockContextRuntime(folder)
    registered = {}
    before = {}
    for source, text in initial_docs.items():
        path = folder / source
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError('Unsafe public source path')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as handle:
            handle.write(text)
        block = runtime.read_file(source)
        if block.content != text:
            raise AssertionError('Initial official read differs from source bytes')
        registered[source] = block.id
        before[source] = {'version': block.source_set[0].version,
                          'content_sha256': hashlib.sha256(block.content.encode()).hexdigest()}
    for source, text in updated_docs.items():
        if text != initial_docs[source]:
            (folder / source).write_text(text)
    reconstructed, trace = {}, []
    for source, block_id in registered.items():
        block = runtime.validate_before_use(block_id)
        if not block.is_valid() or block.content != updated_docs[source]:
            raise AssertionError('Official Concord failed exact current-source refresh: ' + source)
        if block.source_set[0].version != runtime.source_version(source):
            raise AssertionError('Official observation retains an obsolete version')
        for node in json.loads(block.content):
            if node['source'] != source or node['id'] in reconstructed:
                raise ValueError('Source adapter identity mismatch')
            reconstructed[node['id']] = node
        trace.append({'source': source, 'block_id': block_id, 'before': before[source],
                      'version': block.source_set[0].version,
                      'content_sha256': hashlib.sha256(block.content.encode()).hexdigest(),
                      'changed': initial_docs[source] != updated_docs[source],
                      'action': block.metadata.get('last_coherence_action', 'unchanged')})
    result = {'question': initial['question'], 'nodes': [reconstructed[i] for i in ids]}
    if canonical(result) != canonical(updated):
        raise AssertionError('Concord reconstruction differs from complete current public document')
    return result, trace


def run(output):
    from .fixtures import build_suite
    cases = build_suite()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {Path(__file__), Path(__file__).with_name('selection.py'), Path(__file__).with_name('fixtures.py')}
    for module_name, module in tuple(sys.modules.items()):
        if module_name.startswith(('experiments.', 'agentip.', 'block_context.', 'qa_agent.')):
            location = getattr(module, '__file__', None)
            if location:
                path = Path(location).resolve()
                if path.suffix == '.py' and path.is_relative_to(ROOT):
                    files.add(path)
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    save(output / 'fixtures.json', cases)
    protocol = {'modes': MODES, 'budgets': BUDGETS, 'states': STATES, 'base_cases': len(cases),
                'source_hashes': hashes, 'fixtures_sha256': sha(output / 'fixtures.json'),
                'official': verify_official(), 'provider_requests': 0,
                'scope': 'Controlled synthetic source mutation and compact continuation using official Concord whole-source observations, plus common public JSON tree parser.',
                'primary': 'Specified reference evidence completeness; not logically necessary evidence or model answer accuracy.',
                'hypothesis': 'Conservative parent-path closure retains contextual qualifiers that relevance-based leaf selection can omit.',
                'budget': 'UTF-8 bytes of rendered evidence including node/source/parent/reference metadata; common question/system/source directory outside this budget, counted in live tokens.',
                'limitations': 'Synthetic public explicit hierarchy, lexical retrieval, no learned semantic parser; source references are not automatically traversed; no claim of novel tree storage.',
                'live_selection': 'All local_sparse cases, initial and parent_changed, budget 2400; one repeat, four fixed arms. No selection on accuracy or evidence results.'}
    save(output / 'protocol.json', protocol)
    for name, digest in hashes.items():
        destination = output / 'code_snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
        if sha(destination) != digest:
            raise AssertionError('Code freeze differs')
    prepared, rows, freshness = [], [], []
    for case in cases:
        if set(case['snapshots']) != set(STATES) or set(case['evaluator']) != set(STATES):
            raise ValueError('Incomplete frozen snapshot grid')
        for state in STATES:
            current, trace = refreshed_public(case['snapshots']['initial'], case['snapshots'][state],
                                              output / 'workspaces' / case['id'] / state)
            freshness.append({'case_id': case['id'], 'state': state, 'sources': trace})
            original = canonical(current)
            ev = case['evaluator'][state]
            required = set(ev['required_ids'])
            if not required <= {n['id'] for n in current['nodes']}:
                raise ValueError('Unknown specified reference evidence')
            for budget in BUDGETS:
                record = {k: case[k] for k in ('domain', 'seed', 'layout', 'structure')}
                record.update({'case_id': case['id'], 'state': state, 'budget': budget,
                               'public': current, 'evaluator': ev, 'modes': {}})
                for mode in MODES:
                    start = time.perf_counter()
                    result = project(current, mode, budget)
                    elapsed = time.perf_counter() - start
                    if canonical(current) != original:
                        raise AssertionError('Selector mutated public input')
                    record['modes'][mode] = result
                    retained = set(result['selected_ids'])
                    rows.append({k: record[k] for k in ('case_id', 'state', 'domain', 'seed', 'layout', 'structure', 'budget')} |
                                {'mode': mode, 'all_required': required <= retained,
                                 'required_retained': len(required & retained), 'required_count': len(required),
                                 'missing_ids': sorted(required - retained), 'selected_ids': result['selected_ids'],
                                 'charged_bytes': result['charged_bytes'], 'elapsed_seconds': elapsed,
                                 'reference_evidence_fits': len(render_nodes(current, required).encode()) <= budget})
                tree, flat = record['modes']['tree_path_closure'], record['modes']['flat_path_closure']
                if tree['rendered'] != flat['rendered'] or tree['trace'] != flat['trace']:
                    raise AssertionError('Flat ancestor join and tree traversal disagree')
                prepared.append(record)
    save(output / 'prepared.json', prepared)
    save(output / 'rows.json', rows)
    save(output / 'freshness.json', freshness)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['budget'], row['mode']].append(row)
    summary = {'base_cases': len(cases), 'snapshots': len(freshness), 'rows': len(rows),
               'source_validations': sum(len(item['sources']) for item in freshness),
               'changed_sources': sum(s['changed'] for item in freshness for s in item['sources']),
               'flat_tree_identical_projections': len(prepared), 'provider_requests': 0,
               'groups': [{'budget': budget, 'mode': mode, 'n': len(rs),
                           'all_required': sum(r['all_required'] for r in rs),
                           'reference_evidence_fits': sum(r['reference_evidence_fits'] for r in rs),
                           'mean_bytes': round(sum(r['charged_bytes'] for r in rs) / len(rs), 2)}
                          for (budget, mode), rs in sorted(grouped.items())]}
    save(output / 'summary.json', summary)
    for name, expected in hashes.items():
        if sha(ROOT / name) != expected:
            raise AssertionError('Frozen selection source changed during run: ' + name)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
