"""Resource-adapter correctness and explicit boundary tests; no network/API."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections.abc import Mapping

from experiments.session_revalidation import resource_adapters as adapters


class QueryOnlyMapping(Mapping):
    def __getitem__(self, key):
        if key == 'MODE':
            return 'private-value'
        raise KeyError(key)

    def __iter__(self):
        raise AssertionError('must not enumerate environment')

    def __len__(self):
        raise AssertionError('must not inspect whole environment')


class ResourceAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.key = b'fixture-private-hmac-key-0000000000000000'
        self.default = {'python': sys.executable, 'environment': {},
                        'package_roots': [], 'hmac_key': self.key}

    def tearDown(self):
        self.temp.cleanup()

    def sample(self, resources, **kwargs):
        return adapters.snapshot(self.root, resources, **{**self.default, **kwargs})

    def file(self, name='input.txt'):
        return {'id': 'input', 'kind': 'file', 'path': name}

    def sql(self, table='measurements'):
        return {'id': 'db', 'kind': 'sqlite_table', 'path': 'data.db', 'table': table}

    def database(self):
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('CREATE TABLE measurements (id INTEGER, value REAL, note TEXT, raw BLOB)')
            db.execute('CREATE TABLE audit_log (message TEXT)')
            db.executemany('INSERT INTO measurements VALUES (?, ?, ?, ?)',
                           [(1, 2.5, 'α', b'\x00'), (1, 2.5, 'α', b'\x00'), (2, None, '', None)])

    def metadata(self, directory='demo_pkg-1.0.dist-info', name='Demo-Pkg', version='1.0'):
        path = self.root / 'packages' / directory
        path.mkdir(parents=True)
        (path / 'METADATA').write_text('Metadata-Version: 2.1\nName: ' + name + '\nVersion: ' + version + '\n', encoding='utf-8')
        return path

    def test_file_absence_empty_and_bytes_with_exact_cost(self):
        missing = self.sample([self.file()])
        self.assertEqual(missing['facts']['input'], {'kind': 'file', 'exists': False})
        (self.root / 'input.txt').write_bytes(b'')
        empty = self.sample([self.file()])
        self.assertEqual(empty['facts']['input']['sha256'], hashlib.sha256(b'').hexdigest())
        (self.root / 'input.txt').write_bytes(b'abc')
        current = self.sample([self.file()])
        self.assertEqual(current['cost']['file_reads'], 1)
        self.assertEqual(current['cost']['file_bytes'], 3)
        self.assertFalse(current['provenance']['physical_io_measured'])

    def test_directory_selection_new_member_and_unrelated_file(self):
        (self.root / 'data').mkdir()
        (self.root / 'data' / 'b.csv').write_text('b')
        resource = {'id': 'members', 'kind': 'directory_members', 'path': 'data', 'pattern': '*.csv'}
        baseline = self.sample([resource])
        (self.root / 'data' / 'ignore.txt').write_text('x')
        unrelated = self.sample([resource])
        self.assertEqual(baseline['facts'], unrelated['facts'])
        self.assertEqual(unrelated['cost']['directory_entries'], 2)
        (self.root / 'data' / 'a.csv').write_text('a')
        changed = self.sample([resource])
        self.assertEqual(changed['facts']['members']['members'], [
            {'name': 'a.csv', 'type': 'file'}, {'name': 'b.csv', 'type': 'file'}])
        (self.root / 'data' / 'a.csv').write_text('different content')
        self.assertEqual(changed['facts'], self.sample([resource])['facts'])
        self.assertEqual(changed['cost']['file_reads'], 0)

    def test_env_is_query_only_hmac_hidden_and_empty_distinct_from_absent(self):
        resource = {'id': 'mode', 'kind': 'env', 'name': 'MODE'}
        secret = self.sample([resource], environment=QueryOnlyMapping())
        encoded = json.dumps(secret)
        self.assertNotIn('private-value', encoded)
        self.assertNotIn(self.key.decode(), encoded)
        self.assertEqual(secret['cost']['env_queries'], 1)
        self.assertEqual(secret['cost']['env_bytes'], len('private-value'.encode()))
        absent = self.sample([resource])['facts']
        empty = self.sample([resource], environment={'MODE': ''})['facts']
        self.assertNotEqual(absent, empty)
        self.assertEqual(empty, self.sample([resource], environment={'MODE': '', 'UNDECLARED': 'ignored'})['facts'])
        self.assertNotEqual(empty, self.sample([resource], environment={'MODE': ''}, hmac_key=b'x' * 32)['facts'])

    def test_python_real_probe_isolated_and_location_is_not_fact(self):
        marker = self.root / 'business-imported.txt'
        (self.root / 'sitecustomize.py').write_text("open('business-imported.txt', 'w').write('bad')")
        resource = {'id': 'runtime', 'kind': 'python'}
        real = self.sample([resource, {'id': 'runtime2', 'kind': 'python'}])
        self.assertEqual(real['facts']['runtime']['version'], list(sys.version_info[:3]))
        self.assertEqual(real['facts']['runtime'], real['facts']['runtime2'])
        self.assertEqual(real['cost']['probe_calls'], 1)
        self.assertFalse(marker.exists())
        alias = self.root / 'python-alias'
        alias.symlink_to(sys.executable)
        second = self.sample([resource], python=str(alias))
        self.assertEqual(real['facts']['runtime'], second['facts']['runtime'])
        self.assertNotIn('executable', json.dumps(second['facts']))

    def test_python_probe_stderr_is_an_error(self):
        class Result:
            stdout = '{}'
            stderr = 'unexpected warning'
        with patch.object(adapters.subprocess, 'run', return_value=Result()):
            with self.assertRaisesRegex(adapters.ResourceError, 'stderr'):
                self.sample([{'id': 'runtime', 'kind': 'python'}])

    def test_package_missing_present_normalization_and_code_not_certified(self):
        (self.root / 'packages').mkdir()
        resource = {'id': 'distribution', 'kind': 'package', 'name': 'demo_pkg'}
        empty = self.sample([resource], package_roots=['packages'])
        self.assertEqual(empty['facts']['distribution'], {'kind': 'package', 'exists': False, 'name': 'demo-pkg'})
        self.metadata()
        (self.root / 'packages' / 'demo_pkg.py').write_text('raise RuntimeError("do not import")')
        present = self.sample([resource], package_roots=['packages'])
        self.assertEqual(present['facts']['distribution']['version'], '1.0')
        self.assertEqual(present['cost']['package_metadata'], 1)
        self.assertEqual(present['cost']['package_queries'], 1)
        (self.root / 'packages' / 'demo_pkg.py').write_text('completely different code')
        self.assertEqual(present['facts'], self.sample([resource], package_roots=['packages'])['facts'])

    def test_package_duplicate_missing_metadata_and_invalid_version_reject(self):
        resource = {'id': 'distribution', 'kind': 'package', 'name': 'demo-pkg'}
        self.metadata()
        duplicate = self.metadata('demo_pkg-2.0.dist-info', version='2.0')
        with self.assertRaisesRegex(adapters.ResourceError, 'duplicate'):
            self.sample([resource], package_roots=['packages'])
        # Keep fixture directories intact; use a separate explicit scope.
        missing = self.root / 'incomplete' / 'broken-1.dist-info'
        missing.mkdir(parents=True)
        with self.assertRaisesRegex(adapters.ResourceError, 'METADATA missing'):
            self.sample([resource], package_roots=['incomplete'])
        (duplicate / 'METADATA').write_text('Name: Different\nVersion: not-a-version\n')
        with self.assertRaisesRegex(adapters.ResourceError, 'version'):
            self.sample([resource], package_roots=['packages'])

    def test_sqlite_relevant_data_changes_but_unrelated_table_does_not(self):
        self.database()
        before = self.sample([self.sql()])
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('INSERT INTO audit_log VALUES (?)', ('unrelated',))
        unrelated = self.sample([self.sql()])
        self.assertEqual(before['facts'], unrelated['facts'])
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('INSERT INTO measurements VALUES (?, ?, ?, ?)', (3, 9.0, 'new', b'a'))
        after = self.sample([self.sql()])
        self.assertEqual(before['facts']['db']['schema_sha256'], after['facts']['db']['schema_sha256'])
        self.assertNotEqual(before['facts']['db']['rows_sha256'], after['facts']['db']['rows_sha256'])
        self.assertEqual(before['cost']['sql_rows'], 3)
        self.assertEqual(before['cost']['file_reads'], 2)
        self.assertEqual(before['cost']['file_bytes'], 2 * (self.root / 'data.db').stat().st_size)

    def test_sqlite_row_multiset_preserves_duplicates_ignores_order(self):
        self.database()
        first = self.sample([self.sql()])['facts']
        with sqlite3.connect(self.root / 'data.db') as db:
            rows = db.execute('SELECT * FROM measurements').fetchall()
            db.execute('DELETE FROM measurements')
            db.executemany('INSERT INTO measurements VALUES (?, ?, ?, ?)', reversed(rows))
        self.assertEqual(first, self.sample([self.sql()])['facts'])
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('DELETE FROM measurements WHERE rowid = (SELECT min(rowid) FROM measurements WHERE id = 1)')
        self.assertNotEqual(first, self.sample([self.sql()])['facts'])

    def test_sqlite_missing_table_and_database_are_explicit_absence(self):
        self.assertEqual(self.sample([self.sql()])['facts']['db'], {'kind': 'sqlite_table', 'exists': False})
        self.database()
        self.assertEqual(self.sample([self.sql('missing')])['facts']['db'], {'kind': 'sqlite_table', 'exists': False})
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('ALTER TABLE measurements ADD COLUMN extra TEXT')
        self.assertTrue(self.sample([self.sql()])['facts']['db']['exists'])

    def test_sqlite_readonly_no_file_changes_and_sidecars_rejected(self):
        self.database()
        path = self.root / 'data.db'
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        self.sample([self.sql()])
        self.assertEqual(before, (path.read_bytes(), path.stat().st_mtime_ns))
        for suffix in ('-wal', '-shm', '-journal'):
            other = self.root / ('database' + suffix + '.db')
            other.write_bytes(path.read_bytes())
            sidecar = Path(str(other) + suffix)
            sidecar.write_bytes(b'')
            resource = self.sql()
            resource['path'] = other.name
            with self.assertRaisesRegex(adapters.ResourceError, 'sidecar'):
                self.sample([resource])
            self.assertTrue(sidecar.exists())

    def test_closed_wal_database_without_sidecars_rejects_before_open(self):
        connection = sqlite3.connect(self.root / 'data.db')
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE measurements (value INTEGER)')
        connection.commit()
        connection.close()
        self.assertEqual((self.root / 'data.db').read_bytes()[18:20], b'\x02\x02')
        before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.iterdir()}
        self.assertEqual(set(before), {'data.db'})
        with self.assertRaisesRegex(adapters.ResourceError, 'WAL header rejected'):
            self.sample([self.sql()])
        after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.iterdir()}
        self.assertEqual(before, after)

    def test_sqlite_views_generated_columns_and_corruption_reject(self):
        self.database()
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('CREATE VIEW summary AS SELECT * FROM measurements')
            db.execute('CREATE TABLE generated (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2))')
        for table in ('summary', 'generated'):
            with self.subTest(table=table), self.assertRaises(adapters.ResourceError):
                self.sample([self.sql(table)])
        (self.root / 'broken.db').write_bytes(b'not a database')
        resource = self.sql()
        resource['path'] = 'broken.db'
        with self.assertRaises(sqlite3.DatabaseError):
            self.sample([resource])

    def test_budgets_rows_bytes_entries_and_limits_cannot_expand(self):
        self.database()
        with self.assertRaisesRegex(adapters.ResourceError, 'sql_rows'):
            self.sample([self.sql()], limits={'sql_rows': 2})
        with self.assertRaisesRegex(adapters.ResourceError, 'sql_serialized_bytes'):
            self.sample([self.sql()], limits={'sql_serialized_bytes': 1})
        (self.root / 'input.txt').write_text('large')
        with self.assertRaisesRegex(adapters.ResourceError, 'file_bytes'):
            self.sample([self.file()], limits={'file_bytes': 1})
        with self.assertRaisesRegex(adapters.ResourceError, 'directory_entries'):
            self.sample([{'id': 'd', 'kind': 'directory_members', 'path': '.', 'pattern': '*'}], limits={'directory_entries': 0})
        with self.assertRaisesRegex(adapters.ResourceError, 'env_bytes'):
            self.sample([{'id': 'v', 'kind': 'env', 'name': 'MODE'}], environment={'MODE': 'x' * 65537})
        with self.assertRaisesRegex(adapters.ResourceError, 'hard bounds'):
            self.sample([], limits={'files': 129})

    def test_paths_symlinks_schema_keys_and_short_hmac_are_errors(self):
        for path in ('../input.txt', '/tmp/input.txt', './input.txt', 'data//input.txt'):
            with self.subTest(path=path), self.assertRaises(adapters.ResourceError):
                self.sample([self.file(path)])
        (self.root / 'input.txt').write_text('body')
        (self.root / 'alias.txt').symlink_to(self.root / 'input.txt')
        with self.assertRaisesRegex(adapters.ResourceError, 'symbolic'):
            self.sample([self.file('alias.txt')])
        for resource in ({'id': 'x', 'kind': 'remote'}, {**self.file(), 'truncate': True}):
            with self.assertRaisesRegex(adapters.ResourceError, 'schema'):
                self.sample([resource])
        with self.assertRaisesRegex(adapters.ResourceError, '32 bytes'):
            self.sample([], hmac_key=b'short')

    def test_permission_and_concurrent_change_are_errors_not_missing(self):
        (self.root / 'input.txt').write_text('first')
        with patch.object(adapters.os, 'open', side_effect=PermissionError('denied')):
            with self.assertRaises(PermissionError):
                self.sample([self.file()])
        original_read = adapters.os.read
        changed = False
        def concurrent(fd, length):
            nonlocal changed
            body = original_read(fd, length)
            if not changed:
                changed = True
                (self.root / 'input.txt').write_text('changed-size')
            return body
        with patch.object(adapters.os, 'read', side_effect=concurrent):
            with self.assertRaisesRegex(adapters.ResourceError, 'changed during read'):
                self.sample([self.file()])

    def test_sqlite_detects_main_file_change_during_snapshot(self):
        self.database()
        original = adapters._Reader.regular_bytes
        calls = 0
        def mutate(reader, raw):
            nonlocal calls
            body = original(reader, raw)
            calls += 1
            if calls == 1:
                with sqlite3.connect(self.root / 'data.db') as db:
                    db.execute('INSERT INTO audit_log VALUES (?)', ('concurrent',))
            return body
        with patch.object(adapters._Reader, 'regular_bytes', new=mutate):
            with self.assertRaisesRegex(adapters.ResourceError, 'main file changed'):
                self.sample([self.sql()])


if __name__ == '__main__':
    unittest.main()
