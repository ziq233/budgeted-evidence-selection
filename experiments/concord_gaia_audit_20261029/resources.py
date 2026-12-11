"""Freeze public task identities before reading their scenario bodies.

No model invocation, answer-based selection, task substitution or resource
fabrication. Raw scenario bytes and upstream dataset revisions are preserved.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'runs/are-preflight-20261026'
DATA = ROOT / 'data/gaia2-20261026'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def prepare(output, audit):
    import pyarrow.parquet as pq

    output.mkdir(parents=True, exist_ok=False)
    audit.mkdir(parents=True, exist_ok=False)
    prior = json.loads((PRIOR / 'summary.json').read_text())
    pin = json.loads((PRIOR / 'dataset-pin.json').read_text())
    seed = 'concord-native-dynamic-opportunity-20261029-v1'
    protocol = {'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset_repository': pin['repository'], 'dataset_revision': pin['commit'],
        'config': 'adaptability', 'split': 'validation', 'count': 12,
        'selection_seed': seed, 'excluded_previously_used_ids': prior['selected_ids'],
        'selection_rule': 'Read only id, scenario_id and split; exclude four prior IDs, sort SHA256(seed + newline + id), take first12. No scenario-body, length, event, outcome, resource-readiness or answer filtering.',
        'missing_resources': 'No replacement or dropped task. Report resource metadata and fail at unsupported/missing resource access; no fabricated file contents.',
        'source_sha256': sha(__file__),
        'source_commit': prior['source_commit'],
        'prior_pin_sha256': sha(PRIOR / 'dataset-pin.json')}
    # Persist the selection procedure before even reading task identity columns.
    save(audit / 'protocol.json', protocol)
    identities = []
    inputs = {}
    for meta in pin['files']:
        path = DATA / meta['rfilename']
        digest = sha(path)
        if digest != meta['lfs']['sha256'] or path.stat().st_size != meta['size']:
            raise RuntimeError('Pinned public dataset bytes differ')
        inputs[str(path.relative_to(ROOT))] = digest
        table = pq.read_table(path, columns=['id', 'scenario_id', 'split'])
        for index, row in enumerate(table.to_pylist()):
            if row['split'] != 'validation':
                raise ValueError('Unexpected split')
            if row['id'] in protocol['excluded_previously_used_ids']:
                continue
            identities.append({**row, 'source_file': meta['rfilename'], 'row_index': index,
                'rank_hash': hashlib.sha256((seed + '\n' + row['id']).encode()).hexdigest()})
    if len({r['id'] for r in identities}) != len(identities):
        raise ValueError('Duplicate public task identity')
    ranked = sorted(identities, key=lambda r: (r['rank_hash'], r['id']))
    selected = ranked[:protocol['count']]
    if len(selected) != protocol['count']:
        raise ValueError('Insufficient unused task identities')
    selection = {'protocol_sha256': sha(audit / 'protocol.json'), 'dataset_sha256': inputs,
        'scenario_bodies_read_before_selection': False, 'eligible_count': len(ranked),
        'selected': selected, 'frozen_at': datetime.now(timezone.utc).isoformat()}
    save(audit / 'selection.json', selection)
    save(audit / 'identity-inventory.json', ranked)
    selected_map = {r['id']: (i, r) for i, r in enumerate(selected)}
    records = []
    for relative in sorted({r['source_file'] for r in selected}):
        parquet = pq.ParquetFile(DATA / relative)
        for batch in parquet.iter_batches(batch_size=1, columns=['id', 'data']):
            identity = batch.column(0)[0].as_py()
            if identity not in selected_map:
                continue
            i, record = selected_map[identity]
            raw = batch.column(1)[0].as_py().encode('utf-8')
            path = output / f'{i:02d}-{identity}.json'
            with path.open('xb') as handle:
                handle.write(raw)
            records.append({'id': identity, 'scenario_id': record['scenario_id'],
                'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'bytes': len(raw)})
    if len(records) != len(selected):
        raise ValueError('Selected extraction incomplete')
    manifest = {'selection_sha256': sha(audit / 'selection.json'),
        'original_scenario_bytes_preserved': True, 'records': sorted(records, key=lambda r: r['path'])}
    save(audit / 'selected-files.json', manifest)
    print(json.dumps({'status': 'prepared', 'eligible': len(ranked), 'selected': len(records),
        'manifest': str(audit / 'selected-files.json'), 'data_directory': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'data/concord-gaia-audit-20261029')
    parser.add_argument('--audit', type=Path, default=ROOT / 'runs/concord-gaia-readiness-20261029')
    args = parser.parse_args()
    prepare(args.output.resolve(), args.audit.resolve())
