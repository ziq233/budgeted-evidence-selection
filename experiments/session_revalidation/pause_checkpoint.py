"""Goal-rooted pause fingerprints and a read-only resumption check.

This bounded prototype assumes no concurrent workspace or index writes. It
freezes the bytes of a local, single-file SQLite index, independently of inode
metadata. Index hashing is bounded and charged separately from workspace reads.
WAL/journal sidecars are unsupported. The checkpoint is trusted local data, not
a signed attestation. File identity never proves a derived output applicable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import time

from experiments.session_revalidation import core
from experiments.session_revalidation.budget_selection import (
    _Reader, _arguments, _event_limit, _file_limit,
)


VERSION = 'session-revalidation-pause/1'
MAX_INDEX_BYTES = 8 * 1024 * 1024
_POLICIES = {'goal_closure', 'goal_tail_closure'}
_SELECTION_FIELDS = {
    'policy', 'goal_paths', 'goal_seed_ids', 'tail_seed_ids', 'seed_ids',
    'selected_ids', 'selected_paths', 'records', 'edges', 'total_events',
    'file_budget', 'window', 'selection_metadata', 'index_version',
}


def _path(name):
    if not isinstance(name, str) or '\x00' in name:
        raise ValueError('Require a relative regular-file path')
    path = Path(name)
    if (path.is_absolute() or '..' in path.parts or str(path) in ('', '.')
            or str(path) != name):
        raise ValueError('Require a canonical relative regular-file path')


def _fact(fact):
    if not isinstance(fact, dict) or type(fact.get('exists')) is not bool:
        raise ValueError('Invalid file fingerprint existence')
    if not fact['exists']:
        if set(fact) != {'exists'}:
            raise ValueError('Absent file fingerprint must contain only exists')
    elif (set(fact) != {'exists', 'bytes', 'sha256'}
          or type(fact['bytes']) is not int or fact['bytes'] < 0
          or not isinstance(fact['sha256'], str)
          or re.fullmatch('[0-9a-f]{64}', fact['sha256']) is None):
        raise ValueError('Invalid file fingerprint bytes/hash')


def _facts(facts):
    if not isinstance(facts, dict):
        raise ValueError('Invalid observation facts')
    for path, fact in facts.items():
        _path(path)
        _fact(fact)


def _index_version(index):
    """Hash a bounded single-file index; metadata-only changes are immaterial.

    Five metadata checks and exactly ``bytes`` content bytes on success. Content
    hashing is O(index size), not a constant-cost metadata lookup. The before/
    after identity check detects ordinary concurrent rewrites; concurrency is
    still outside the prototype's coverage.
    """
    path = Path(index).resolve()
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Require a regular single-file SQLite index')
    if info.st_size > MAX_INDEX_BYTES:
        raise ValueError('Index byte budget exceeded')
    for suffix in ('-wal', '-shm', '-journal'):
        if Path(str(path) + suffix).exists():
            raise ValueError('Index sidecars unsupported; require a quiescent single-file index')
    digest, size = hashlib.sha256(), 0
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            size += len(block)
            if size > MAX_INDEX_BYTES:
                raise ValueError('Index byte budget exceeded during read')
            digest.update(block)
    after = path.stat()
    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Index changed during content hashing')
    if size != after.st_size:
        raise ValueError('Index byte count changed during content hashing')
    return {'bytes': size, 'sha256': digest.hexdigest()}


def _same_index(index, version):
    if _index_version(index) != version:
        raise ValueError('Index changed after selection or during observation')


def plan_goals(index, goal_paths, file_budget, window=8, include_recent=False):
    """Select complete ancestors of declared produced artifacts, optionally tail.

    Goals are caller declarations, never inferred from current changes or an
    expected answer. Every goal must have a valid recorded producer. No partial
    event or ancestor truncation is permitted to fit a budget.
    """
    _arguments('closure', file_budget, window)
    if type(include_recent) is not bool:
        raise ValueError('include_recent must be a boolean')
    if not isinstance(goal_paths, (list, tuple)) or not goal_paths:
        raise ValueError('Declare at least one goal path')
    for path in goal_paths:
        _path(path)
    goals = sorted(set(goal_paths))
    _file_limit(goals, file_budget)
    version = _index_version(index)
    reader = _Reader(index)
    try:
        total = reader.total()
        producer_facts, goal_seeds = {}, set()
        for path in goals:
            rows = list(reader.rows('SELECT seq,fact FROM producers WHERE path=?', (path,)))
            if len(rows) != 1:
                raise ValueError('Goal has no recorded producer: ' + path)
            seq, raw = rows[0]
            if type(seq) is not int or not 1 <= seq <= total:
                raise ValueError('Invalid goal producer observation: ' + path)
            fact = json.loads(raw)
            _fact(fact)
            if not fact['exists']:
                raise ValueError('Goal producer fact must exist: ' + path)
            producer_facts[path] = (seq, fact)
            goal_seeds.add(seq)
        tail_seeds = set()
        if include_recent:
            tail_seeds = {row[0] for row in reader.rows(
                'SELECT seq FROM events ORDER BY seq DESC LIMIT ?', (window,))}
        seeds = goal_seeds | tail_seeds
        pending, records, edges, paths = list(seeds), {}, {}, set()
        while pending:
            seq = pending.pop()
            if type(seq) is not int or not 1 <= seq <= total:
                raise ValueError('Invalid selected observation ID')
            if seq in records:
                continue
            facts = reader.event(seq)
            _facts(facts)
            records[seq] = facts
            _event_limit(records)
            paths.update(facts)
            _file_limit(paths, file_budget)
            edges[seq] = reader.edges(seq)
            pending.extend(edges[seq])
        for path, (seq, fact) in producer_facts.items():
            if records[seq].get(path) != fact:
                raise ValueError('Goal producer fact does not match observation: ' + path)
        _same_index(index, version)
        metadata = dict(reader.cost)
        metadata.update(producer_rows_read=len(goals), index_metadata_checks=10,
                        index_validation_passes=2, index_validation_bytes=2 * version['bytes'])
        return {
            'policy': 'goal_tail_closure' if include_recent else 'goal_closure',
            'goal_paths': goals, 'goal_seed_ids': sorted(goal_seeds),
            'tail_seed_ids': sorted(tail_seeds), 'seed_ids': sorted(seeds),
            'selected_ids': sorted(records), 'selected_paths': sorted(paths),
            'records': {str(seq): records[seq] for seq in sorted(records)},
            'edges': {str(seq): edges[seq] for seq in sorted(records)},
            'total_events': total, 'file_budget': file_budget, 'window': window,
            'selection_metadata': metadata, 'index_version': version,
        }
    finally:
        reader.close()


def _verify(index, selection):
    if not isinstance(selection, dict) or set(selection) != _SELECTION_FIELDS:
        raise ValueError('Invalid serialized goal selection fields')
    if not isinstance(selection['policy'], str) or selection['policy'] not in _POLICIES:
        raise ValueError('Invalid goal selection policy')
    _same_index(index, selection['index_version'])
    canonical = plan_goals(index, selection['goal_paths'], selection['file_budget'],
                           selection['window'], selection['policy'] == 'goal_tail_closure')
    for field in _SELECTION_FIELDS - {'selection_metadata'}:
        # JSON distinguishes true, 1, and 1.0; Python equality does not. Reject
        # type-altered serialized evidence even when its value compares equal.
        if json.dumps(selection[field], sort_keys=True, allow_nan=False) != json.dumps(
                canonical[field], sort_keys=True, allow_nan=False):
            raise ValueError('Selected scope/facts do not match canonical policy: ' + field)
    # Cost metadata is measured again, not trusted as a supplied performance claim.
    if json.dumps(selection['selection_metadata'], sort_keys=True, allow_nan=False) != json.dumps(
            canonical['selection_metadata'], sort_keys=True, allow_nan=False):
        raise ValueError('Selection metadata does not match canonical verification')
    cost = dict(canonical['selection_metadata'])
    cost['index_metadata_checks'] += 5
    cost['index_validation_passes'] += 1
    cost['index_validation_bytes'] += canonical['index_version']['bytes']
    return cost


def _compare(records, edges, facts):
    direct = {seq: sorted(path for path, old in recorded.items() if facts[path] != old)
              for seq, recorded in records.items()}
    direct = {seq: paths for seq, paths in direct.items() if paths}
    affected = _propagate(set(direct), edges)
    return direct, affected


def _propagate(direct, edges):
    affected = set(direct)
    for seq in sorted(edges):
        if any(parent in affected for parent in edges[seq]):
            affected.add(seq)
    return affected


def capture_pause(workspace, index, goal_paths, file_budget, window=8, include_recent=False):
    """Capture selected file identities at pause, without retaining file bodies."""
    started = time.perf_counter()
    selection = plan_goals(index, goal_paths, file_budget, window, include_recent)
    facts, size = core.snapshots(Path(workspace), selection['selected_paths'])
    _same_index(index, selection['index_version'])
    return {
        'version': VERSION, 'selection': selection, 'pause_facts': facts,
        'capture_metadata': {
            'checked_files': len(facts), 'read_bytes': size,
            'selection_metadata': dict(selection['selection_metadata']),
            'index_metadata_checks_after_snapshot': 5,
            'index_validation_bytes_after_snapshot': selection['index_version']['bytes'],
            'index_validation_bytes': (selection['selection_metadata']['index_validation_bytes']
                                       + selection['index_version']['bytes']),
            'index_validation_passes': 3,
            'hard_index_byte_limit': MAX_INDEX_BYTES,
            'elapsed_ms': round((time.perf_counter() - started) * 1000, 3),
        },
        'model_calls': 0,
    }


def check_pause(workspace, index, checkpoint):
    """Read each selected file once, separating pause drift from old invalidity.

    ``affected_ids`` compares current bytes to recorded historical evidence;
    ``newly_affected_ids`` is that set minus the affected set already at pause.
    An A -> B -> A change can therefore appear in ``changed_since_pause`` yet
    have no newly affected historical observation. Nothing here discovers
    unrecorded dependencies or certifies business correctness.
    """
    started = time.perf_counter()
    if not isinstance(checkpoint, dict) or checkpoint.get('version') != VERSION:
        raise ValueError('Invalid pause checkpoint version')
    if not {'selection', 'pause_facts', 'capture_metadata', 'model_calls'} <= set(checkpoint):
        raise ValueError('Incomplete pause checkpoint')
    selection = checkpoint['selection']
    verification = _verify(index, selection)
    pause = checkpoint['pause_facts']
    _facts(pause)
    if set(pause) != set(selection['selected_paths']):
        raise ValueError('Pause fingerprints do not match selected scope')
    current, size = core.snapshots(Path(workspace), selection['selected_paths'])
    _same_index(index, selection['index_version'])
    records = {int(seq): facts for seq, facts in selection['records'].items()}
    edges = {int(seq): parents for seq, parents in selection['edges'].items()}
    old_direct, old_affected = _compare(records, edges, pause)
    direct, affected = _compare(records, edges, current)
    pause_changes = sorted(path for path in current if current[path] != pause[path])
    pause_changed_set = set(pause_changes)
    drift_direct = {seq for seq, facts in records.items() if pause_changed_set & set(facts)}
    drift_affected = _propagate(drift_direct, edges)
    changes = sorted({path for paths in direct.values() for path in paths})
    goals_affected = sorted(affected & set(selection['goal_seed_ids']))
    notice = '\n'.join([
        f'Checked {len(current)} files from {len(records)}/{selection["total_events"]} '
        'observations rooted at declared goals; limited static file coverage. '
        'Objects outside this scope remain unchecked.',
        *[f'Changed since pause: {path}' for path in pause_changes],
        *([] if pause_changes else ['No selected file changed since pause.']),
        *[f'Different from recorded historical evidence: {path}' for path in changes],
        *([f'Observations already requiring review at pause: {sorted(old_affected)}.']
          if old_affected else []),
        *([f'Observations requiring review now: {sorted(affected)}; '
           f'affected goal producers: {goals_affected}.'] if affected else []),
        'Unchanged output bytes do not establish current applicability. '
        'This check does not certify business correctness.',
    ])
    metadata = dict(selection['selection_metadata'])
    metadata['verification'] = verification
    return {
        'policy': selection['policy'], 'goal_paths': selection['goal_paths'],
        'goal_seed_ids': selection['goal_seed_ids'], 'tail_seed_ids': selection['tail_seed_ids'],
        'seed_ids': selection['seed_ids'], 'selected_ids': selection['selected_ids'],
        'selected_paths': sorted(current), 'total_events': selection['total_events'],
        'window': selection['window'], 'file_budget': selection['file_budget'],
        'changed_since_pause': pause_changes, 'historical_changed_paths': changes,
        'direct_changed_ids': sorted(direct), 'affected_ids': sorted(affected),
        'stale_at_pause_ids': sorted(old_direct), 'affected_at_pause_ids': sorted(old_affected),
        'newly_affected_ids': sorted(affected - old_affected),
        'goal_affected_ids': goals_affected,
        'changed_since_pause_direct_ids': sorted(drift_direct),
        'changed_since_pause_affected_ids': sorted(drift_affected),
        'checked_files': len(current), 'read_bytes': size, 'model_calls': 0,
        'notice': notice, 'selection_metadata': metadata,
        'verification_metadata': verification, 'index_metadata_checks_after_snapshot': 5,
        'index_validation_bytes_after_snapshot': selection['index_version']['bytes'],
        'index_validation_bytes': (verification['index_validation_bytes']
                                   + selection['index_version']['bytes']),
        'index_validation_passes': verification['index_validation_passes'] + 1,
        'budget': {'unit': 'unique_current_paths', 'limit': selection['file_budget'],
                   'used': len(current), 'hard_event_limit': core.MAX_EVENTS,
                   'hard_byte_limit': core.MAX_BYTES, 'hard_index_byte_limit': MAX_INDEX_BYTES},
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture = commands.add_parser('capture', help='Write a new pause checkpoint, never overwrite')
    check = commands.add_parser('check', help='Compare an existing checkpoint with current files')
    for command in (capture, check):
        command.add_argument('--workspace', type=Path, required=True)
        command.add_argument('--index', type=Path, required=True)
    capture.add_argument('--goal', action='append', required=True)
    capture.add_argument('--file-budget', type=int, required=True)
    capture.add_argument('--window', type=int, default=8)
    capture.add_argument('--include-recent', action='store_true')
    capture.add_argument('--output', type=Path, required=True)
    check.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'capture':
        result = capture_pause(args.workspace, args.index, args.goal, args.file_budget,
                               args.window, args.include_recent)
        with args.output.open('x', encoding='utf-8') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    else:
        checkpoint = json.loads(args.checkpoint.read_text(encoding='utf-8'))
        result = check_pause(args.workspace, args.index, checkpoint)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
