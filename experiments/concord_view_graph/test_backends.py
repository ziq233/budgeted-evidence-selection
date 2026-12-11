"""Resource adapter checks using isolated, disposable test-owned fixtures."""
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing

from .backends import FileSnapshotBackend, SQLiteSnapshotBackend
from .core import Engine, PartitionQuery


class BackendTests(unittest.TestCase):
    def test_files_detect_html_edit_addition_and_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'page.html'
            path.write_text('<h1>one</h1>')
            backend = FileSnapshotBackend(root)
            first = backend.snapshot()
            self.assertEqual(backend.snapshot().revision, first.revision)
            path.write_text('<h1>two</h1>')
            (root / 'new.txt').write_text('new')
            second = backend.snapshot()
            self.assertGreater(second.revision, first.revision)
            self.assertEqual(second.records['page.html'], '<h1>two</h1>')
            path.unlink()
            self.assertNotIn('page.html', backend.snapshot().records)
            self.assertGreater(backend.counters['bytes_read'], 0)

    def test_invalid_utf8_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'bad').write_bytes(b'\xff')
            with self.assertRaises(UnicodeDecodeError):
                FileSnapshotBackend(directory).snapshot()

    def test_removed_root_is_error_not_an_empty_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'domain'
            root.mkdir()
            backend = FileSnapshotBackend(root)
            backend.snapshot()
            root.rmdir()
            with self.assertRaises(FileNotFoundError):
                backend.snapshot()

    def test_symlink_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'actual').write_text('data')
            (root / 'link').symlink_to(root / 'actual')
            with self.assertRaisesRegex(ValueError, 'Symlinks'):
                FileSnapshotBackend(root).snapshot()

    def test_detected_file_race_fails_engine_instead_of_returning_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'item'
            path.write_text('original')

            class RacingBackend(FileSnapshotBackend):
                racing = False

                def _collect(self):
                    result = super()._collect()
                    if self.racing:
                        path.write_text(path.read_text() + 'changed')
                    return result

            backend = RacingBackend(directory)
            engine = Engine(backend)
            engine.register_query(PartitionQuery('read', '', lambda key, value: value,
                                                  lambda parts: ''.join(parts.values())))
            backend.racing = True
            with self.assertRaisesRegex(RuntimeError, 'changed during'):
                engine.refresh()
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                engine.read('read')

    def test_sqlite_snapshot_sees_committed_changes_and_missing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'resources.db'
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute('CREATE TABLE resource_records(resource_key TEXT PRIMARY KEY, content TEXT NOT NULL)')
                connection.execute('INSERT INTO resource_records VALUES (?, ?)', ('group/a', 'old'))
            backend = SQLiteSnapshotBackend(database)
            first = backend.snapshot()
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute('UPDATE resource_records SET content = ?', ('new',))
                connection.execute('INSERT INTO resource_records VALUES (?, ?)', ('group/b', 'more'))
            second = backend.snapshot()
            self.assertEqual(dict(first.records), {'group/a': 'old'})
            self.assertEqual(dict(second.records), {'group/a': 'new', 'group/b': 'more'})
            self.assertGreater(second.revision, first.revision)

    def test_sqlite_missing_database_and_invalid_schema_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'resources.db'
            with self.assertRaises(FileNotFoundError):
                SQLiteSnapshotBackend(database)
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute('CREATE TABLE wrong_table(x TEXT)')
            with self.assertRaises(sqlite3.OperationalError):
                SQLiteSnapshotBackend(database).snapshot()
            with self.assertRaises(ValueError):
                SQLiteSnapshotBackend(database, table='resource_records; DROP TABLE wrong_table')


if __name__ == '__main__':
    unittest.main()
