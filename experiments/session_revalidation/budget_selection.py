"""Metadata-only scope selection under one explicit file-read budget.

The file budget counts unique current paths, not SQLite metadata reads or bytes.
Those costs are reported separately. No policy receives mutation labels. A
partial recent-files event says nothing about its unselected objects.
"""
import json
from pathlib import Path
import sqlite3
import time

from experiments.session_revalidation import core


POLICIES = {'all', 'closure', 'tail_budget', 'recent_files'}


def _arguments(policy, file_budget, window):
    if policy not in POLICIES:
        raise ValueError('Invalid selection policy')
    if type(file_budget) is not int or not 1 <= file_budget <= core.MAX_OBJECTS:
        raise ValueError('File budget must be an integer between 1 and 128')
    if type(window) is not int or window < 1:
        raise ValueError('Invalid selection window')


class _Reader:
    def __init__(self, index):
        self.db = sqlite3.connect(Path(index).resolve().as_uri() + '?mode=ro', uri=True)
        self.db.execute('PRAGMA query_only=ON')
        self.cost = {'sql_queries': 0, 'sql_rows_returned': 0,
                     'event_rows_read': 0, 'fact_entries_read': 0,
                     'edge_rows_read': 0}

    def close(self):
        self.db.close()

    def rows(self, sql, arguments=()):
        self.cost['sql_queries'] += 1
        for row in self.db.execute(sql, arguments):
            self.cost['sql_rows_returned'] += 1
            yield row

    def total(self):
        rows = list(self.rows("SELECT value FROM metadata WHERE key='event_count'"))
        if len(rows) != 1 or type(rows[0][0]) is not int or rows[0][0] < 0:
            raise ValueError('Invalid event-count metadata')
        return rows[0][0]

    def facts(self, raw):
        self.cost['event_rows_read'] += 1
        facts = json.loads(raw)
        if not isinstance(facts, dict):
            raise ValueError('Invalid observation facts')
        self.cost['fact_entries_read'] += len(facts)
        return facts

    def event(self, seq):
        rows = list(self.rows('SELECT facts FROM events WHERE seq=?', (seq,)))
        if len(rows) != 1:
            raise ValueError('Dependency points to absent observation')
        return self.facts(rows[0][0])

    def edges(self, seq):
        parents = [row[0] for row in self.rows(
            'SELECT parent FROM edges WHERE child=? ORDER BY parent', (seq,))]
        self.cost['edge_rows_read'] += len(parents)
        if any(type(parent) is not int or parent < 1 or parent >= seq for parent in parents):
            raise ValueError('Invalid temporal dependency edge')
        return parents


def _file_limit(paths, file_budget):
    if len(paths) > file_budget:
        raise ValueError('File budget exceeded; selection is not truncated')


def _event_limit(records):
    if len(records) > core.MAX_EVENTS:
        raise ValueError('Event budget exceeded')


def plan(index, policy, file_budget, window=8):
    """Choose scope using the recorded index; never read the current workspace.

    ``closure`` retains the exact fixed-window ancestor closure or raises.
    ``tail_budget`` retains the longest whole-event contiguous suffix fitting K;
    the first event that would exceed K ends selection, without skipping it.
    ``recent_files`` ranks paths by last observation descending and path ascending,
    then compares every recorded fact for the selected paths (partial events).
    """
    _arguments(policy, file_budget, window)
    reader = _Reader(index)
    try:
        total = reader.total()
        records, edges, paths, seeds, partial = {}, {}, set(), [], []
        if policy in {'all', 'recent_files'} and total > core.MAX_EVENTS:
            raise ValueError('Event budget exceeded for full metadata scan')
        if policy in {'all', 'closure'}:
            seeds = [row[0] for row in reader.rows(
                'SELECT seq FROM events ORDER BY seq DESC LIMIT ?',
                (total if policy == 'all' else window,))]
            pending = list(seeds)
            while pending:
                seq = pending.pop()
                if seq in records:
                    continue
                records[seq] = reader.event(seq)
                _event_limit(records)
                paths.update(records[seq])
                _file_limit(paths, file_budget)
                edges[seq] = reader.edges(seq)
                if policy == 'closure':
                    pending.extend(edges[seq])
        elif policy == 'tail_budget':
            for seq, raw in reader.rows('SELECT seq,facts FROM events ORDER BY seq DESC'):
                facts = reader.facts(raw)
                expanded = paths | set(facts)
                if len(expanded) > file_budget:
                    break
                records[seq] = facts
                _event_limit(records)
                paths = expanded
                edges[seq] = reader.edges(seq)
            seeds = list(records)
        else:
            all_records, latest = {}, {}
            for seq, raw in reader.rows('SELECT seq,facts FROM events ORDER BY seq ASC'):
                all_records[seq] = reader.facts(raw)
                _event_limit(all_records)
                latest.update({path: seq for path in all_records[seq]})
            ranked = sorted(latest, key=lambda path: (-latest[path], path))
            paths = set(ranked[:file_budget])
            seeds = sorted({latest[path] for path in paths})
            for seq, facts in all_records.items():
                chosen = {path: fact for path, fact in facts.items() if path in paths}
                if chosen:
                    records[seq] = chosen
                    edges[seq] = reader.edges(seq)
                    if len(chosen) != len(facts):
                        partial.append(seq)
        return {
            'policy': policy, 'window': window, 'file_budget': file_budget,
            'total_events': total, 'seed_ids': sorted(seeds),
            'selected_ids': sorted(records), 'selected_paths': sorted(paths),
            'records': {str(seq): records[seq] for seq in sorted(records)},
            'edges': {str(seq): edges[seq] for seq in sorted(records)},
            'partial_event_ids': sorted(partial),
            'selection_metadata': dict(reader.cost),
        }
    finally:
        reader.close()


def _verify(index, selection):
    """Reject stale or malformed serialized plans before reading current files."""
    _arguments(selection['policy'], selection['file_budget'], selection['window'])
    ids, paths = selection['selected_ids'], selection['selected_paths']
    if (ids != sorted(set(ids)) or any(type(seq) is not int or seq < 1 for seq in ids)
            or paths != sorted(set(paths)) or any(not isinstance(path, str) for path in paths)):
        raise ValueError('Invalid selected observations/paths')
    _event_limit(ids)
    _file_limit(paths, selection['file_budget'])
    if (set(selection['records']) != {str(seq) for seq in ids}
            or set(selection['edges']) != set(selection['records'])
            or set(paths) != {path for facts in selection['records'].values() for path in facts}
            or not set(selection['seed_ids']) <= set(ids)):
        raise ValueError('Inconsistent selected scope')
    # Matching the retained facts alone is insufficient: a caller could remove
    # an entire event and thereby label an incomplete scope as all/closure.
    # Recompute the canonical metadata-only selection for every policy, including
    # the maximal tail and file-recency ranking. Account for this extra work.
    canonical = plan(index, selection['policy'], selection['file_budget'], selection['window'])
    if canonical['total_events'] != selection['total_events']:
        raise ValueError('Index changed after selection')
    for field in ('seed_ids', 'selected_ids', 'selected_paths', 'partial_event_ids'):
        if selection[field] != canonical[field]:
            raise ValueError('Selected scope does not match policy: ' + field)
    if selection['records'] != canonical['records']:
        raise ValueError('Selected facts do not match index')
    if selection['edges'] != canonical['edges']:
        raise ValueError('Selected dependency edges do not match index')
    return dict(canonical['selection_metadata'])


def check_plan(workspace, index, selection):
    """Check each selected path once; unselected paths remain unchecked."""
    started = time.perf_counter()
    verification_cost = _verify(index, selection)
    current, size = core.snapshots(Path(workspace), selection['selected_paths'])
    records = {int(seq): facts for seq, facts in selection['records'].items()}
    edges = {int(seq): parents for seq, parents in selection['edges'].items()}
    direct = {seq: sorted(path for path, old in facts.items() if current[path] != old)
              for seq, facts in records.items()}
    direct = {seq: paths for seq, paths in direct.items() if paths}
    affected = set(direct)
    for seq in sorted(records):
        if any(parent in affected for parent in edges[seq]):
            affected.add(seq)
    changes = sorted({path for paths in direct.values() for path in paths})
    total = selection['total_events']
    notice = '\n'.join([
        f'Checked {len(current)} files from {len(records)}/{total} observations; '
        'limited static file coverage. Objects outside this scope remain unchecked.',
        *[f'Changed since recorded observation: {path}' for path in changes],
        *([f'Observations requiring review: {sorted(affected)}. '
           'Includes recorded upstream dependencies; unchanged output bytes do not establish current applicability.']
          if affected else []),
    ])
    metadata = dict(selection['selection_metadata'])
    metadata['verification'] = verification_cost
    metadata['includes_partial_events'] = bool(selection['partial_event_ids'])
    return {
        'policy': selection['policy'], 'window': selection['window'],
        'total_events': total, 'seed_ids': selection['seed_ids'],
        'selected_ids': selection['selected_ids'], 'selected_paths': sorted(current),
        'partial_event_ids': selection['partial_event_ids'],
        'changed_paths': changes, 'direct_changed_ids': sorted(direct),
        'affected_ids': sorted(affected), 'checked_files': len(current), 'read_bytes': size,
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 3),
        'notice': notice, 'model_calls': 0,
        'selection_metadata': metadata, 'file_budget': selection['file_budget'],
        'budget': {'unit': 'unique_current_paths', 'limit': selection['file_budget'],
                   'used': len(current), 'hard_event_limit': core.MAX_EVENTS,
                   'hard_byte_limit': core.MAX_BYTES},
    }


def revalidate_budget(workspace, index, policy, file_budget, window=8):
    started = time.perf_counter()
    result = check_plan(workspace, index, plan(index, policy, file_budget, window))
    result['elapsed_ms'] = round((time.perf_counter() - started) * 1000, 3)
    return result
