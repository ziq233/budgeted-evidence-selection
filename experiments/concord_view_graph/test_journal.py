"""Adversarial transactional journal checks, using only temporary databases."""
from pathlib import Path
from contextlib import closing
import sqlite3
import tempfile
import unittest

from .core import Engine, PartitionQuery
from .sqlite_journal import SQLiteJournalBackend, TABLE, TRIGGERS, install_journal


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.database = self.root / 'records.sqlite3'
        self.create_database(self.database)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def create_database(path, declaration='resource_key TEXT PRIMARY KEY, content TEXT NOT NULL'):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute('CREATE TABLE resource_records (' + declaration + ')')

    def write(self, sql, parameters=()):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(sql, parameters)

    def attach(self, records=None):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.executemany('INSERT INTO resource_records VALUES (?,?)', (records or {}).items())
        install_journal(self.database)
        backend = SQLiteJournalBackend(self.database)
        initial = backend.snapshot()
        self.assertEqual(dict(initial.records), records or {})
        return backend

    def direct(self):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            return dict(connection.execute('SELECT resource_key, content FROM resource_records'))

    def test_initial_snapshot_reads_current_rows_once(self):
        backend = self.attach({'docs/a': 'one', 'docs/b': 'two'})
        first = backend.snapshot()
        second = backend.snapshot()
        self.assertEqual(first, second)
        self.assertEqual(backend.counters['records_read'], 2)
        self.assertEqual(backend.counters['events_read'], 0)

    def test_empty_result_becomes_member_and_returns_to_empty(self):
        install_journal(self.database)
        backend = SQLiteJournalBackend(self.database)
        engine = Engine(backend)
        engine.register_query(PartitionQuery('q', 'docs',
            lambda key, value: key if 'needle' in value else None,
            lambda parts: '\n'.join(parts.values())))
        self.assertEqual(engine.read('q').content, '')
        self.write('INSERT INTO resource_records VALUES (?,?)', ('docs/a', 'needle'))
        engine.refresh()
        self.assertEqual(engine.read('q').content, 'docs/a')
        self.write('DELETE FROM resource_records WHERE resource_key=?', ('docs/a',))
        engine.refresh()
        self.assertEqual(engine.read('q').content, '')

    def test_key_rename_removes_old_identity(self):
        backend = self.attach({'docs/a': 'value'})
        self.write('UPDATE resource_records SET resource_key=? WHERE resource_key=?', ('other/b', 'docs/a'))
        self.assertEqual(dict(backend.snapshot().records), {'other/b': 'value'})
        self.assertEqual(backend.counters['events_read'], 2)

    def test_independent_writer_updates_and_deletes(self):
        backend = self.attach({'docs/a': 'one', 'docs/b': 'two'})
        self.write('UPDATE resource_records SET content=? WHERE resource_key=?', ('new', 'docs/a'))
        self.write('DELETE FROM resource_records WHERE resource_key=?', ('docs/b',))
        self.assertEqual(dict(backend.snapshot().records), self.direct())
        self.assertEqual(backend.counters['records_read'], 2)
        self.assertEqual(backend.counters['events_read'], 2)

    def test_multiple_updates_in_one_transaction_match_current_relation(self):
        backend = self.attach({'docs/a': 'one', 'docs/b': 'two'})
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute('UPDATE resource_records SET content=? WHERE resource_key=?', ('two', 'docs/a'))
            connection.execute('UPDATE resource_records SET content=? WHERE resource_key=?', ('three', 'docs/a'))
            connection.execute('DELETE FROM resource_records WHERE resource_key=?', ('docs/b',))
            connection.execute('INSERT INTO resource_records VALUES (?,?)', ('docs/c', 'four'))
        self.assertEqual(dict(backend.snapshot().records), self.direct())
        self.assertEqual(backend.counters['events_read'], 4)

    def test_rolled_back_transaction_emits_no_committed_events(self):
        backend = self.attach({'docs/a': 'one'})
        before = backend.snapshot()
        connection = sqlite3.connect(self.database)
        try:
            connection.execute('BEGIN')
            connection.execute('UPDATE resource_records SET content=?', ('uncommitted',))
            connection.execute('INSERT INTO resource_records VALUES (?,?)', ('docs/b', 'temporary'))
            connection.rollback()
        finally:
            connection.close()
        self.assertEqual(backend.snapshot(), before)
        self.assertEqual(backend.counters['events_read'], 0)

    def test_committed_events_before_first_snapshot_use_full_current_relation(self):
        install_journal(self.database)
        self.write('INSERT INTO resource_records VALUES (?,?)', ('docs/a', 'one'))
        self.write('UPDATE resource_records SET content=?', ('two',))
        backend = SQLiteJournalBackend(self.database)
        self.assertEqual(dict(backend.snapshot().records), {'docs/a': 'two'})
        self.assertEqual(backend.counters['records_read'], 1)
        self.assertEqual(backend.counters['events_read'], 0)

    def test_insert_or_replace_same_key_works_with_default_and_recursive_triggers(self):
        backend = self.attach({'docs/a': 'one'})
        for recursive in (0, 1):
            with self.subTest(recursive_triggers=recursive):
                with closing(sqlite3.connect(self.database)) as connection, connection:
                    connection.execute(f'PRAGMA recursive_triggers={recursive}')
                    connection.execute('INSERT OR REPLACE INTO resource_records VALUES (?,?)',
                                       ('docs/a', f'replaced-{recursive}'))
                self.assertEqual(dict(backend.snapshot().records), self.direct())

    def test_unread_middle_sequence_gap_raises_and_latches(self):
        backend = self.attach({'docs/a': 'one'})
        for value in ('two', 'three', 'four'):
            self.write('UPDATE resource_records SET content=?', (value,))
        self.write(f'DELETE FROM {TABLE} WHERE seq=2')
        with self.assertRaisesRegex(RuntimeError, 'gap'):
            backend.snapshot()
        self.assertEqual(backend._records, {'docs/a': 'one'})
        self.assertEqual(backend._cursor, 0)
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            backend.snapshot()

    def test_missing_tail_raises(self):
        backend = self.attach({'docs/a': 'one'})
        self.write('UPDATE resource_records SET content=?', ('two',))
        self.write(f'DELETE FROM {TABLE}')
        with self.assertRaisesRegex(RuntimeError, 'tail'):
            backend.snapshot()

    def test_consumed_tail_removed_raises(self):
        backend = self.attach({'docs/a': 'one'})
        self.write('UPDATE resource_records SET content=?', ('two',))
        backend.snapshot()
        self.write(f'DELETE FROM {TABLE}')
        with self.assertRaisesRegex(RuntimeError, 'tail|backwards'):
            backend.snapshot()

    def test_schema_change_aborts_even_if_unrelated(self):
        backend = self.attach({'docs/a': 'one'})
        self.write('CREATE TABLE unrelated (value TEXT)')
        with self.assertRaisesRegex(RuntimeError, 'schema'):
            backend.snapshot()

    def test_drop_and_restore_trigger_does_not_hide_uncaptured_write(self):
        backend = self.attach({'docs/a': 'one'})
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute('DROP TRIGGER _concord_view_update')
            connection.execute('UPDATE resource_records SET content=?', ('uncaptured',))
            connection.execute(TRIGGERS['_concord_view_update'])
        with self.assertRaisesRegex(RuntimeError, 'schema'):
            backend.snapshot()

    def test_removed_trigger_detected(self):
        backend = self.attach({'docs/a': 'one'})
        self.write('DROP TRIGGER _concord_view_update')
        with self.assertRaisesRegex(RuntimeError, 'trigger'):
            backend.snapshot()

    def test_database_disappearance_latches_connection_failure(self):
        backend = self.attach({'docs/a': 'one'})
        self.database.unlink()  # This test owns the temporary database.
        with self.assertRaises(sqlite3.Error):
            backend.snapshot()
        self.create_database(self.database)
        install_journal(self.database)
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            backend.snapshot()

    def test_installation_is_explicit_and_not_repeated(self):
        backend = SQLiteJournalBackend(self.database)
        with self.assertRaises(RuntimeError):
            backend.snapshot()
        install_journal(self.database)
        with self.assertRaises(sqlite3.Error):
            install_journal(self.database)

    def test_secondary_unique_constraint_rejected(self):
        path = self.root / 'secondary.sqlite3'
        self.create_database(path, 'resource_key TEXT PRIMARY KEY, content TEXT NOT NULL UNIQUE')
        with self.assertRaises(ValueError):
            install_journal(path)

    def test_secondary_unique_index_rejected(self):
        self.write('CREATE UNIQUE INDEX unique_content ON resource_records(content)')
        with self.assertRaises(ValueError):
            install_journal(self.database)

    def test_nonbinary_primary_key_collation_rejected(self):
        for collation in ('NOCASE', 'RTRIM'):
            with self.subTest(collation=collation):
                path = self.root / f'{collation}.sqlite3'
                self.create_database(path, f'resource_key TEXT PRIMARY KEY COLLATE {collation}, content TEXT NOT NULL')
                with self.assertRaises(ValueError):
                    install_journal(path)

    def test_extra_columns_rejected(self):
        path = self.root / 'extra.sqlite3'
        self.create_database(path, 'resource_key TEXT PRIMARY KEY, content TEXT NOT NULL, extra TEXT')
        with self.assertRaises(ValueError):
            install_journal(path)


if __name__ == '__main__':
    unittest.main()
