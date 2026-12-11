"""Offline research prototype: indexed revalidation of bounded file observations.

This is not an arbitrary Python/shell effect analyser. The reused parser supplies
static candidates only; even an empty unknown list is not a completeness proof.
The pilot assumes no concurrent workspace modification during a tool action or
revalidation. No business answers, mutation labels, or model clients live here.
"""
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from agentip.eee.v3.checkpoint import safe_file, fingerprint
from agentip.eee.v3.dependencies import analyze_script


MAX_OBJECTS = 128
MAX_EVENTS = 256
MAX_BYTES = 8 * 1024 * 1024


def snapshots(workspace, paths):
    names = sorted(set(paths))
    if len(names) > MAX_OBJECTS:
        raise ValueError('Object budget exceeded')
    facts, size = {}, 0
    for name in names:
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or str(p) in ('', '.'):
            raise ValueError('Require a relative regular-file path')
        path = safe_file(workspace, name)
        if path.is_file() and size + path.stat().st_size > MAX_BYTES:
            raise ValueError('Byte budget exceeded')
        facts[name] = fingerprint(path)
        size += facts[name].get('bytes', 0)
        if size > MAX_BYTES:
            raise ValueError('Byte budget exceeded during read')
    return facts, size


class Recorder:
    """One identical evidence schema for all tasks; no task-specific tables."""

    def __init__(self, workspace, index):
        self.workspace = Path(workspace).resolve()
        self.index = Path(index)
        with self.index.open('xb'):
            pass
        self.db = sqlite3.connect(self.index)
        self.db.executescript('''
            CREATE TABLE events(seq INTEGER PRIMARY KEY, kind TEXT, facts TEXT);
            CREATE TABLE edges(child INTEGER, parent INTEGER,
                               PRIMARY KEY(child,parent));
            CREATE TABLE producers(path TEXT PRIMARY KEY, seq INTEGER, fact TEXT);
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value INTEGER);
            INSERT INTO metadata VALUES('event_count',0);
        ''')
        self.capture_bytes = 0

    def close(self):
        self.db.close()

    def _append(self, kind, facts, reads, writes):
        parents = set()
        for path in reads:
            producer = self.db.execute(
                'SELECT seq,fact FROM producers WHERE path=?', (path,)).fetchone()
            # A same-named file with different bytes is not the old output.
            if producer and json.loads(producer[1]) == facts[path]:
                parents.add(producer[0])
        with self.db:
            cursor = self.db.execute('INSERT INTO events(kind,facts) VALUES(?,?)',
                                     (kind, json.dumps(facts, sort_keys=True)))
            seq = cursor.lastrowid
            self.db.executemany('INSERT INTO edges VALUES(?,?)',
                                [(seq, parent) for parent in sorted(parents)])
            for path in writes:
                self.db.execute('INSERT OR REPLACE INTO producers VALUES(?,?,?)',
                                (path, seq, json.dumps(facts[path], sort_keys=True)))
            self.db.execute("UPDATE metadata SET value=? WHERE key='event_count'", (seq,))
        return seq

    def read(self, path):
        facts, size = snapshots(self.workspace, [path])
        self.capture_bytes += size
        if not facts[path]['exists']:
            raise FileNotFoundError(path)
        return self._append('read_file', facts, [path], [])

    def prepare_python(self, script):
        source_path = safe_file(self.workspace, script)
        if source_path.stat().st_size > 200_000:
            raise ValueError('Source exceeds 200 KB')
        source = source_path.read_bytes()
        self.capture_bytes += len(source)
        info = analyze_script(source.decode('utf-8'), script)
        if info['unknown']:
            raise ValueError('Unsupported static candidates: ' + ','.join(info['unknown']))
        if set(info['modules']) - {'json', 'pathlib'}:
            raise ValueError('Pilot supports pathlib/json scripts only')
        reads = sorted(set([script, *info['inputs']]))
        if set(reads) & set(info['outputs']):
            raise ValueError('In-place transformation outside pilot coverage')
        facts, size = snapshots(self.workspace, reads)
        self.capture_bytes += size
        if facts[script].get('sha256') != hashlib.sha256(source).hexdigest():
            raise RuntimeError('Source changed during dependency extraction')
        if any(not fact['exists'] for fact in facts.values()):
            raise FileNotFoundError('Required input absent before execution')
        return {'reads': reads, 'writes': info['outputs'], 'before': facts}

    def finish_python(self, prepared):
        facts, size = snapshots(self.workspace, prepared['reads'] + prepared['writes'])
        self.capture_bytes += size
        if any(facts[p] != v for p, v in prepared['before'].items()):
            raise RuntimeError('Read dependency changed during execution')
        if any(not facts[p]['exists'] for p in prepared['writes']):
            raise RuntimeError('Declared output absent after execution')
        return self._append('python_static_candidates', facts,
                            prepared['reads'], prepared['writes'])


def revalidate(workspace, index, policy, window=8, max_events=MAX_EVENTS):
    """Read an indexed tail and optional parent closure, without loading history."""
    if policy not in {'all', 'tail', 'closure'} or type(window) is not int or window < 1:
        raise ValueError('Invalid selection policy/window')
    started = time.perf_counter()
    db = sqlite3.connect(Path(index).resolve().as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    try:
        total = db.execute("SELECT value FROM metadata WHERE key='event_count'").fetchone()[0]
        if policy == 'all' and total > max_events:
            raise ValueError('Event budget exceeded')
        seeds = [r[0] for r in db.execute(
            'SELECT seq FROM events ORDER BY seq DESC LIMIT ?',
            (total if policy == 'all' else window,))]
        selected, pending, records, edges = set(), list(seeds), {}, {}
        while pending:
            seq = pending.pop()
            if seq in selected:
                continue
            if len(selected) >= max_events:
                raise ValueError('Event budget exceeded')
            selected.add(seq)
            row = db.execute('SELECT facts FROM events WHERE seq=?', (seq,)).fetchone()
            if row is None:
                raise ValueError('Dependency points to absent observation')
            records[seq] = json.loads(row[0])
            edges[seq] = [r[0] for r in db.execute('SELECT parent FROM edges WHERE child=?', (seq,))]
            if any(parent >= seq for parent in edges[seq]):
                raise ValueError('Invalid temporal dependency edge')
            if policy == 'closure':
                pending.extend(edges[seq])
        current, size = snapshots(Path(workspace), {p for f in records.values() for p in f})
        direct = {seq: sorted(p for p, old in facts.items() if current[p] != old)
                  for seq, facts in records.items()}
        direct = {seq: paths for seq, paths in direct.items() if paths}
        affected = set(direct)
        for seq in sorted(selected):
            if any(parent in affected for parent in edges[seq]):
                affected.add(seq)
        changes = sorted({p for paths in direct.values() for p in paths})
        notice = '\n'.join([
            f'Checked {len(current)} files from {len(selected)}/{total} observations; '
            'limited static file coverage. Objects outside this scope remain unchecked.',
            *[f'Changed since recorded observation: {p}' for p in changes],
            *([f'Observations requiring review: {sorted(affected)}. '
               'Includes recorded upstream dependencies; unchanged output bytes do not establish current applicability.']
              if affected else []),
        ])
        return {'policy': policy, 'window': window, 'total_events': total,
                'seed_ids': sorted(seeds), 'selected_ids': sorted(selected),
                'selected_paths': sorted(current), 'changed_paths': changes,
                'direct_changed_ids': sorted(direct), 'affected_ids': sorted(affected),
                'checked_files': len(current), 'read_bytes': size,
                'elapsed_ms': round((time.perf_counter() - started) * 1000, 3),
                'notice': notice, 'model_calls': 0}
    finally:
        db.close()
