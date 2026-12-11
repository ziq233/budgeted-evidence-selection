"""Snapshot adapters for UTF-8 files and a SQLite resource-record relation.

Discovery is intentionally explicit and counted: these adapters scan their
domain. The query engine does not claim to eliminate that work. SQLite uses a
read transaction; files use two complete collections and reject disagreement.
The latter detects many races but is not an atomic filesystem snapshot and
cannot exclude ABA changes. Concurrent arbitrary filesystem writers are outside
the file adapter's guarantee; use a quiescent boundary or snapshot filesystem.
"""
from collections import Counter
from pathlib import Path
import re
import sqlite3

from .core import Snapshot


class _Versions:
    def __init__(self):
        self.counters = Counter()
        self._records = None
        self._revision = 0

    def _finish(self, records):
        if self._records is None or records != self._records:
            self._revision += 1
        self._records = dict(records)
        self.counters['snapshots'] += 1
        return Snapshot(self._revision, records)


class FileSnapshotBackend(_Versions):
    """All regular UTF-8 files below one root; symlinks are rejected."""
    def __init__(self, root):
        super().__init__()
        self.root = Path(root)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError('Expected a real snapshot directory')
        self.root = self.root.resolve()

    def _collect(self):
        if not self.root.exists():
            raise FileNotFoundError(self.root)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError('Snapshot root must remain a real directory')
        result = {}
        for path in sorted(self.root.rglob('*')):
            if path.is_symlink():
                raise ValueError('Symlinks are outside the file snapshot contract')
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError('Non-regular resource in snapshot domain')
            payload = path.read_bytes()
            result[path.relative_to(self.root).as_posix()] = payload.decode('utf-8')
            self.counters['records_read'] += 1
            self.counters['bytes_read'] += len(payload)
        self.counters['collections'] += 1
        return result

    def snapshot(self):
        first = self._collect()
        second = self._collect()
        if first != second:
            raise RuntimeError('File domain changed during snapshot collection')
        return self._finish(first)


class SQLiteSnapshotBackend(_Versions):
    """Snapshot of TEXT resource_key/content columns, not arbitrary SQL parsing.

    A row can represent any document, configuration object or API record. Query
    operators run against the same generic record snapshot as the file adapter.
    The table name is configuration, never interpolated without validation.
    """
    def __init__(self, database, table='resource_records'):
        super().__init__()
        self.database = Path(database).resolve()
        if not self.database.is_file():
            raise FileNotFoundError(self.database)
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', table):
            raise ValueError('Invalid table identifier')
        self.table = table

    def snapshot(self):
        connection = sqlite3.connect(self.database.as_uri() + '?mode=ro', uri=True)
        try:
            connection.execute('PRAGMA query_only = ON')
            connection.execute('BEGIN')
            rows = connection.execute(
                f'SELECT resource_key, content FROM "{self.table}" ORDER BY resource_key'
            ).fetchall()
            records = {}
            for key, value in rows:
                if not isinstance(key, str) or not isinstance(value, str):
                    raise TypeError('Snapshot keys and values must be TEXT')
                if key in records:
                    raise ValueError('Snapshot keys must be unique')
                records[key] = value
                self.counters['records_read'] += 1
                self.counters['bytes_read'] += len(key.encode()) + len(value.encode())
            connection.commit()
        finally:
            connection.close()
        self.counters['collections'] += 1
        return self._finish(records)


class MemorySnapshotBackend(_Versions):
    """Explicit in-memory fixture adapter; not used as an error fallback."""
    def __init__(self, records):
        super().__init__()
        self.records = dict(records)

    def snapshot(self):
        self.counters['collections'] += 1
        self.counters['records_read'] += len(self.records)
        self.counters['bytes_read'] += sum(len(k.encode()) + len(v.encode())
                                           for k, v in self.records.items())
        return self._finish(self.records)
