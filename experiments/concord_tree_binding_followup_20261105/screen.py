"""Freeze and evaluate development or independent structural fixtures offline."""
from collections import defaultdict
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from experiments.concord_migration.transport import canonical
from experiments.concord_tree_binding_20261105.diagnostic import ROOT, PREVIOUS
from experiments.concord_tree_synthetic_20261105.screen import construct, verify_official
from .projection import MODES, project


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(canonical(value)+b'\n')


def freeze(output, cases, kind):
    output.mkdir(parents=True, exist_ok=False)
    old = read(ROOT/'runs/concord-tree-binding-benchmark-20261105-v2/protocol.json')
    hashes = dict(old['source_hashes'])
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in Path(__file__).parent.glob('*.py')})
    save(output/'fixtures.json', cases)
    protocol = {'scope': kind, 'fixtures_sha256': sha(output/'fixtures.json'),
                'source_hashes': hashes, 'official': verify_official(), 'modes': MODES,
                'budgets': [2400, 4800, 8000] if kind == 'structural' else [2400, 4800], 'provider_requests': 0,
                'metric': 'All necessary raw evidence retained, not model answer accuracy or token saving.',
                'selection': 'Every frozen case, no selection by score or answer.',
                'source_updates_tested': False,
                'hypothesis': 'Independent query-item matching prevents cross-item word mixing; source routing can combine descriptors distributed across sibling blocks. Witness text is included and charged.',
                'limitations': 'Explicit numbered query contract; fixed lexical relation rules; source routing is also implementable with a flat inverted index, so this does not prove tree storage is necessary.'}
    save(output/'protocol.json', protocol)
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Source changed while freezing: '+name)
        destination = output/'code_snapshot'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write((ROOT/name).read_bytes())
    return protocol


def run(kind, output):
    if kind == 'development':
        cases = [c for c in read(PREVIOUS/'fixtures.json') if c['budget'] == 2400]
        old = {c['id']: c for c in read(PREVIOUS/'prepared.json')}
    elif kind == 'structural':
        from .structural_fixtures import build_cases
        cases = build_cases()
        old = None
    else:
        raise ValueError('Unknown offline cohort')
    protocol = freeze(output, cases, kind)
    rows, prepared = [], []
    for case in cases:
        if old is not None:
            previous = old[case['id']]
            stock = previous['modes']['stock']['messages']
            parts = {int(i): value for i, value in previous['observation_parts'].items()}
            positions = {tuple(v['position']): v['id'] for v in previous['block_position_ids']}
            sources = previous['modes']['stock']['sources']
        else:
            stock, parts, positions, sources = construct(case, output/'workspaces'/case['id'])
        original = canonical([stock, parts])
        ev = case['evaluator']
        required = set(ev['evidence_ids'] if 'evidence_ids' in ev else ev['fact_ids']+ev['decision_ids'])
        for budget in protocol['budgets']:
            record = {'id': case['id']+'--b'+str(budget), 'case': case, 'budget': budget,
                      'stock': stock, 'parts': parts, 'sources': sources,
                      'positions': [{'position': list(p), 'id': v} for p, v in sorted(positions.items())], 'modes': {}}
            for mode in MODES:
                start = time.perf_counter()
                sent, stats = project(stock, parts, mode, budget)
                elapsed = time.perf_counter()-start
                if canonical([stock, parts]) != original:
                    raise AssertionError('Selector changed its public input')
                kept = {positions[tuple(p)] for p in stats['kept_positions']}
                row = {'case': case['id'], 'cohort': kind, 'budget': budget, 'mode': mode,
                       'factors': case['factors'], 'all_required': required <= kept,
                       'required_count': len(required), 'required_kept': len(required & kept),
                       'kept_ids': sorted(kept), 'missing_ids': sorted(required-kept),
                       'body_bytes': stats['old_kept_bytes'],
                       'charged_bytes': stats['charged_bytes'], 'elapsed_seconds': elapsed}
                rows.append(row)
                record['modes'][mode] = {'statistics': stats}
            prepared.append(record)
    save(output/'prepared.json', prepared)
    save(output/'rows.json', rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['budget'], row['mode']].append(row)
    summary = {'scope': kind, 'base_cases': len(cases), 'rows': len(rows), 'provider_requests': 0,
               'groups': [{'budget': budget, 'mode': mode, 'n': len(rs),
                           'all_required': sum(r['all_required'] for r in rs),
                           'required_kept': sum(r['required_kept'] for r in rs),
                           'required_count': sum(r['required_count'] for r in rs)}
                          for (budget, mode), rs in sorted(groups.items())]}
    save(output/'summary.json', summary)
    for name, digest in protocol['source_hashes'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Source changed during offline evaluation: '+name)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort', choices=('development', 'structural'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.cohort, args.output)
