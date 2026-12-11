"""Transactional change discovery for the generic SQLite resource adapter.

Ordinary SQL writers to the contracted resource_records relation are captured by triggers, including
key changes and deletes. Installation is explicit and never performed as an
error fallback. Trigger/schema changes, missing events and cursor regression
raise. No journal retention or repair is automatic. The engine still copies and
diffs an in-memory snapshot; reduced database reads are not an O(delta) claim for
the entire engine and are not token savings.
Direct mutation of journal payloads or SQLite metadata is outside this trusted
change-capture contract; sequence checks detect loss, not arbitrary tampering.
"""
from pathlib import Path
import sqlite3
from contextlib import closing

from .backends import _Versions


TABLE = '_concord_view_changes'
TRIGGERS = {
    '_concord_view_insert': f'''CREATE TRIGGER _concord_view_insert AFTER INSERT ON resource_records
        BEGIN INSERT INTO {TABLE}(resource_key, deleted, content)
        VALUES(NEW.resource_key, 0, NEW.content); END''',
    '_concord_view_delete': f'''CREATE TRIGGER _concord_view_delete AFTER DELETE ON resource_records
        BEGIN INSERT INTO {TABLE}(resource_key, deleted, content)
        VALUES(OLD.resource_key, 1, NULL); END''',
    '_concord_view_update': f'''CREATE TRIGGER _concord_view_update AFTER UPDATE ON resource_records
        BEGIN INSERT INTO {TABLE}(resource_key, deleted, content)
        SELECT OLD.resource_key, 1, NULL WHERE OLD.resource_key <> NEW.resource_key;
        INSERT INTO {TABLE}(resource_key, deleted, content)
        VALUES(NEW.resource_key, 0, NEW.content); END''',
}


def install_journal(database):
    """Explicitly add a new journal to an existing resource_records relation."""
    database = Path(database)
    if not database.is_file():
        raise FileNotFoundError(database)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute('BEGIN IMMEDIATE')
        columns = connection.execute('PRAGMA table_info(resource_records)').fetchall()
        if [(c[1], c[2].upper(), c[5]) for c in columns] != [
                ('resource_key', 'TEXT', 1), ('content', 'TEXT', 0)]:
            raise ValueError('Journal requires the resource_key/content TEXT relation')
        indexes = connection.execute('PRAGMA index_list(resource_records)').fetchall()
        if any(row[2] and row[3] != 'pk' for row in indexes):
            raise ValueError('Secondary UNIQUE constraints are outside the journal contract')
        primary = [row[1] for row in indexes if row[3] == 'pk']
        if len(primary) != 1:
            raise ValueError('Expected one binary resource key index')
        key_columns = connection.execute(
            'SELECT name, coll FROM pragma_index_xinfo(?) WHERE key = 1', (primary[0],)).fetchall()
        if key_columns != [('resource_key', 'BINARY')]:
            raise ValueError('Resource key primary index must use BINARY collation')
        connection.execute(f'''CREATE TABLE {TABLE}(
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            resource_key TEXT NOT NULL,
            deleted INTEGER NOT NULL CHECK(deleted IN (0, 1)),
            content TEXT)''')
        for sql in TRIGGERS.values():
            connection.execute(sql)


def _normalized(sql):
    return ' '.join(sql.rstrip(';').split())


class SQLiteJournalBackend(_Versions):
    def __init__(self, database):
        super().__init__()
        self.database = Path(database).resolve()
        if not self.database.is_file():
            raise FileNotFoundError(self.database)
        self._cursor = None
        self._schema_version = None
        self._failure = None

    def snapshot(self):
        if self._failure is not None:
            raise RuntimeError('SQLite journal backend is failed') from self._failure
        connection = None
        try:
            connection = sqlite3.connect(self.database.as_uri() + '?mode=ro', uri=True)
            connection.execute('PRAGMA query_only = ON')
            connection.execute('BEGIN')
            schema = connection.execute('PRAGMA schema_version').fetchone()[0]
            definitions = dict(connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND name LIKE '_concord_view_%'"
            ).fetchall())
            if {k: _normalized(v) for k, v in definitions.items()} != {
                    k: _normalized(v) for k, v in TRIGGERS.items()}:
                raise RuntimeError('Required change-capture triggers are missing or modified')
            if self._schema_version is not None and schema != self._schema_version:
                raise RuntimeError('Database schema changed after journal attachment')
            maximum = connection.execute(f'SELECT COALESCE(MAX(seq), 0) FROM {TABLE}').fetchone()[0]
            allocated = connection.execute('SELECT seq FROM sqlite_sequence WHERE name = ?', (TABLE,)).fetchone()
            high_watermark = allocated[0] if allocated is not None else 0
            if maximum != high_watermark:
                raise RuntimeError('Journal tail is missing')
            if self._cursor is None:
                records = {}
                rows = connection.execute('SELECT resource_key, content FROM resource_records ORDER BY resource_key').fetchall()
                for key, content in rows:
                    if not isinstance(key, str) or not isinstance(content, str):
                        raise TypeError('Resource keys and contents must be TEXT')
                    if key in records:
                        raise ValueError('Duplicate resource key')
                    records[key] = content
                    self.counters['records_read'] += 1
                    self.counters['bytes_read'] += len(key.encode()) + len(content.encode())
            else:
                if maximum < self._cursor:
                    raise RuntimeError('Journal cursor moved backwards')
                events = connection.execute(
                    f'SELECT seq, resource_key, deleted, content FROM {TABLE} WHERE seq > ? ORDER BY seq',
                    (self._cursor,)).fetchall()
                if [event[0] for event in events] != list(range(self._cursor + 1, maximum + 1)):
                    raise RuntimeError('Journal sequence gap')
                records = dict(self._records)
                for seq, key, deleted, content in events:
                    if not isinstance(key, str) or deleted not in (0, 1):
                        raise TypeError('Invalid journal event')
                    if deleted:
                        if content is not None or key not in records:
                            raise ValueError('Invalid deletion event')
                        del records[key]
                    else:
                        if not isinstance(content, str):
                            raise TypeError('Invalid journal content')
                        records[key] = content
                    self.counters['events_read'] += 1
                    self.counters['bytes_read'] += len(key.encode()) + (len(content.encode()) if content is not None else 0)
            connection.commit()
            result = self._finish(records)
            self._cursor, self._schema_version = maximum, schema
            self.counters['transactions'] += 1
            return result
        except Exception as exc:
            self._failure = exc
            raise
        finally:
            if connection is not None:
                connection.close()
