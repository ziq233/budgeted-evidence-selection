"""Freeze branch policy on previous cases, then evaluate independent new text."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

from experiments.concord_migration.transport import canonical
from experiments.concord_tree_generalization_20261106.offline import refreshed_public, verify_official
from experiments.concord_tree_scoped_20261106.presentation import view
from .selection import MODES, project, render_nodes

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / 'runs/concord-tree-scoped-20261106/holdout-v1'
BUDGETS = (1200, 2400, 4800)
STATES = ('initial', 'parent_changed', 'leaf_changed', 'unrelated_changed')
LIVE_ARMS = ('full', 'source_bundle', 'tree_path_closure', 'demand_path_witness_refs',
             'branch_rank_refs', 'branch_title_refs')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(canonical(data) + b'\n')


def freeze(output, cohort, cases, parent_run=None):
    hashes = {str(Path(__file__).relative_to(ROOT)): sha(__file__)}
    for name, module in tuple(sys.modules.items()):
        if name.startswith(('experiments.', 'agentip.', 'block_context.', 'qa_agent.')):
            location = getattr(module, '__file__', None)
            if location:
                path = Path(location).resolve()
                if path.suffix == '.py' and path.is_relative_to(ROOT):
                    hashes[str(path.relative_to(ROOT))] = sha(path)
    upstream = {str(PREVIOUS / name): sha(PREVIOUS / name)
                for name in ('protocol.json', 'fixtures.json', 'prepared.json')}
    if parent_run is not None:
        previous = read(parent_run / 'protocol.json')
        for key in ('experiments/concord_tree_branch_20261107/selection.py',
                    'experiments/concord_tree_scoped_20261106/presentation.py'):
            if hashes[key] != previous['source_hashes'][key]:
                raise ValueError('Selector or presentation changed after development freeze')
        upstream[str(parent_run / 'protocol.json')] = sha(parent_run / 'protocol.json')
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'fixtures.json', cases)
    protocol = {'cohort': cohort, 'base_cases': len(cases), 'budgets': BUDGETS, 'states': STATES,
                'modes': MODES, 'source_hashes': hashes, 'upstream_files': upstream,
                'fixtures_sha256': sha(output / 'fixtures.json'), 'official': verify_official(),
                'model_calls': 0, 'presentation': 'Common natural document preorder, unchanged raw text and IDs.',
                'primary': 'Specified sufficient-reference coverage; neither necessity nor answer accuracy.',
                'hypothesis': 'Public sibling-header contrasts prevent cross-branch word aggregation; removing novelty stopping can recover affordable evidence.',
                'ablations': 'Old path arm versus only routed branches, only no-novelty stopping, and both; complete matched subtree shares routing.',
                'limits': 'Controlled-language public trees; only explicit one-token header contrasts; paragraph demands; unknown scope remains ambiguous. No tree-storage novelty claim.',
                'live_selection': 'Holdout seed71; every 4-domain x 2-layout x 2-structure(local_sparse,cross_source) x 2-state(initial,parent_changed) cell. No result filtering.',
                'live_arms': LIVE_ARMS, 'live_budget': 2400, 'live_repeats': 2,
                'live_gate': 'Separate single-response reference-labelled reader diagnosis must pass all32 before comparing algorithms; references never enter selection.'}
    save(output / 'protocol.json', protocol)
    for name, digest in hashes.items():
        raw = (ROOT / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Source changed during freeze')
        target = output / 'code_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(raw)
    return protocol


def run(cohort, output, parent_run=None):
    if cohort == 'development':
        cases = read(PREVIOUS / 'fixtures.json')
        old = {(r['case_id'], r['state']): r for r in read(PREVIOUS / 'prepared.json') if r['budget'] == 2400}
    elif cohort == 'holdout':
        if parent_run is None:
            raise ValueError('Holdout requires frozen development')
        from .fixtures import build_suite
        cases, old = build_suite(), None
    else:
        raise ValueError('Unknown cohort')
    output = Path(output)
    protocol = freeze(output, cohort, cases, parent_run)
    rows, prepared, freshness = [], [], []
    try:
        for case in cases:
            for state in STATES:
                if old is not None:
                    current = old[case['id'], state]['public']
                    if canonical(current) != canonical(view(case['snapshots'][state], 'document')):
                        raise ValueError('Reused actual observation differs from frozen public snapshot')
                    trace = {'reuse_verified_run': str(PREVIOUS), 'case_id': case['id'], 'state': state}
                else:
                    initial = json.loads(canonical(case['snapshots']['initial']))
                    updated = json.loads(canonical(case['snapshots'][state]))
                    current, trace = refreshed_public(initial, updated, output / 'workspaces' / case['id'] / state)
                shown = view(current, 'document')
                freshness.append({'case_id': case['id'], 'state': state, 'trace': trace,
                                  'refreshed_sha256': hashlib.sha256(canonical(current)).hexdigest(),
                                  'shown_sha256': hashlib.sha256(canonical(shown)).hexdigest()})
                required = set(case['evaluator'][state]['required_ids'])
                original = canonical(shown)
                for budget in BUDGETS:
                    entry = {key: case[key] for key in ('domain', 'layout', 'structure', 'seed')}
                    entry.update({'case_id': case['id'], 'state': state, 'budget': budget, 'public': shown,
                                  'evaluator': case['evaluator'][state], 'modes': {}})
                    for mode in MODES:
                        start = time.perf_counter()
                        result = project(shown, mode, budget)
                        elapsed = time.perf_counter() - start
                        if canonical(shown) != original:
                            raise AssertionError('Selector mutated input')
                        entry['modes'][mode] = result
                        kept = set(result['selected_ids'])
                        row = {key: entry[key] for key in ('case_id', 'state', 'budget', 'domain', 'layout', 'structure', 'seed')}
                        row.update({'mode': mode, 'all_required': required <= kept,
                                    'required_count': len(required), 'required_kept': len(required & kept),
                                    'missing_ids': sorted(required - kept), 'selected_ids': result['selected_ids'],
                                    'charged_bytes': result['charged_bytes'], 'elapsed_seconds': elapsed,
                                    'reference_fits': len(render_nodes(shown, required).encode()) <= budget})
                        rows.append(row)
                    prepared.append(entry)
        save(output / 'prepared.json', prepared)
        save(output / 'rows.json', rows)
        save(output / 'freshness.json', freshness)
        groups = defaultdict(list)
        for row in rows:
            groups[row['budget'], row['mode']].append(row)
        summary = {'cohort': cohort, 'base_cases': len(cases), 'snapshots': len(freshness),
                   'projections': len(rows), 'model_calls': 0,
                   'groups': [{'budget': b, 'mode': m, 'n': len(rs),
                               'all_required': sum(r['all_required'] for r in rs),
                               'reference_fits': sum(r['reference_fits'] for r in rs),
                               'mean_bytes': round(sum(r['charged_bytes'] for r in rs) / len(rs), 2)}
                              for (b, m), rs in sorted(groups.items())]}
        for name, digest in protocol['source_hashes'].items():
            if sha(ROOT / name) != digest:
                raise ValueError('Frozen source changed during screen: ' + name)
        save(output / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        save(output / 'failure.json', {'status': 'failed', 'stage': 'offline',
                                      'error': type(exc).__name__ + ': ' + str(exc),
                                      'completed_projections': len(rows), 'provider_requests': 0})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort', choices=('development', 'holdout'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent-run', type=Path)
    args = parser.parse_args()
    run(args.cohort, args.output, args.parent_run)
