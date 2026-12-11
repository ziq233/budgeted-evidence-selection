"""Exact-value receipts, selector granularity, and explicit refusal tests."""
from collections.abc import Mapping
import errno
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import receipt_tools as tools
from experiments.session_revalidation import resource_adapters as adapters


class DeclaredMapping(Mapping):
    def __getitem__(self, key):
        if key == 'MODE':
            return 'private-unpersisted-value'
        raise KeyError(key)

    def __iter__(self):
        raise AssertionError('environment enumeration is forbidden')

    def __len__(self):
        raise AssertionError('whole environment inspection is forbidden')


class ReceiptToolsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.key = b'private-receipt-test-key-0000000000000000'

    def tearDown(self):
        self.temporary.cleanup()

    def read(self, selector, **kwargs):
        return tools.observe(self.root, selector, **{
            'environment': {}, 'hmac_key': self.key, **kwargs})

    def select(self, **kwargs):
        return {'kind': 'sqlite_select', 'path': 'data.db',
                'table': 'samples', 'columns': ['id', 'value'],
                'where_eq': {'included': 1}, **kwargs}

    def database(self):
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('CREATE TABLE samples (id INTEGER, value REAL, included INTEGER, note TEXT)')
            db.execute('CREATE TABLE audit_log (message TEXT)')
            db.executemany('INSERT INTO samples VALUES (?, ?, ?, ?)', [
                (2, 8.5, 1, 'second'), (1, 2.5, 1, 'first'),
                (1, 2.5, 1, 'duplicate'), (3, 100.0, 0, 'excluded')])

    def test_file_exact_value_bytes_hash_missing_empty_and_invalid_utf8(self):
        selector = {'kind': 'file', 'path': 'input.txt'}
        self.assertEqual(self.read(selector)['value'], None)
        self.assertEqual(self.read(selector)['fact'], {'kind': 'file', 'exists': False})
        body = 'value: α\r\n'.encode('utf-8')
        (self.root / 'input.txt').write_bytes(body)
        result = self.read(selector)
        self.assertEqual(result['value'].encode('utf-8'), body)
        self.assertEqual(result['fact'], {'kind': 'file', 'exists': True,
                                         'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()})
        self.assertEqual(result['cost']['file_reads'], 1)
        self.assertEqual(result['cost']['file_bytes'], len(body))
        (self.root / 'input.txt').write_bytes(b'')
        self.assertEqual(self.read(selector)['value'], '')
        (self.root / 'input.txt').write_bytes(b'\xff')
        with self.assertRaises(UnicodeDecodeError):
            self.read(selector)

    def test_directory_value_fact_are_sorted_separate_and_selective(self):
        (self.root / 'inputs').mkdir()
        (self.root / 'inputs/b.csv').write_text('b')
        (self.root / 'inputs/a.csv').write_text('a')
        (self.root / 'inputs/ignore.txt').write_text('x')
        selector = {'kind': 'directory_members', 'path': 'inputs', 'pattern': '*.csv'}
        result = self.read(selector)
        self.assertEqual(result['value'], [{'name': 'a.csv', 'type': 'file'},
                                           {'name': 'b.csv', 'type': 'file'}])
        self.assertEqual(result['value'], result['fact']['members'])
        self.assertEqual(result['cost']['directory_entries'], 3)
        result['value'][0]['name'] = 'consumer mutation'
        self.assertEqual(result['fact']['members'][0]['name'], 'a.csv')
        (self.root / 'inputs/ignore.txt').write_text('modified')
        self.assertEqual(result['fact'], self.read(selector)['fact'])
        (self.root / 'inputs/c.csv').write_text('c')
        self.assertNotEqual(result['fact'], self.read(selector)['fact'])
        self.assertIsNone(self.read({**selector, 'path': 'missing'})['value'])

    def test_env_hmac_without_enumeration_secret_persistence_or_key_exposure(self):
        selector = {'kind': 'env', 'name': 'MODE'}
        result = self.read(selector, environment=DeclaredMapping())
        self.assertEqual(result['value'], 'private-unpersisted-value')
        persisted = json.dumps({key: value for key, value in result.items() if key != 'value'})
        self.assertNotIn(result['value'], persisted)
        self.assertNotIn(self.key.decode(), persisted)
        self.assertEqual(result['cost']['env_queries'], 1)
        self.assertEqual(result['cost']['env_bytes'], len(result['value'].encode()))
        absent = self.read(selector)
        empty = self.read(selector, environment={'MODE': ''})
        self.assertIsNone(absent['value'])
        self.assertEqual(empty['value'], '')
        self.assertNotEqual(absent['fact'], empty['fact'])
        self.assertNotEqual(empty['fact'], self.read(selector, environment={'MODE': ''}, hmac_key=b'x' * 32)['fact'])
        with self.assertRaisesRegex(tools.ResourceError, '^declared environment value is not valid UTF-8 text$'):
            self.read(selector, environment={'MODE': 'secret\ud800'})

    def test_sql_projection_ignores_unselected_row_column_and_other_table(self):
        self.database()
        before = self.read(self.select())
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('UPDATE samples SET value = 1000 WHERE included = 0')
            db.execute("UPDATE samples SET note = 'changed but not selected'")
            db.execute("INSERT INTO audit_log VALUES ('unrelated')")
            db.execute('ALTER TABLE samples ADD COLUMN unused TEXT')
        after = self.read(self.select())
        self.assertEqual(before['value'], after['value'])
        self.assertEqual(before['fact'], after['fact'])
        self.assertEqual(after['cost']['sql_rows'], 3)
        self.assertEqual(after['cost']['file_reads'], 2)
        self.assertEqual(after['cost']['file_bytes'], 2 * (self.root / 'data.db').stat().st_size)
        self.assertFalse(after['provenance']['physical_io_measured'])
        self.assertGreater(after['cost']['sql_metadata_rows'], 0)

    def test_sql_selected_change_and_zero_to_matching_row_change(self):
        self.database()
        before = self.read(self.select())
        empty_selector = self.select(where_eq={'id': 99})
        empty = self.read(empty_selector)
        self.assertEqual(empty['value'], [])
        self.assertEqual(empty['fact']['rows'], 0)
        self.assertEqual(empty['fact']['rows_sha256'], hashlib.sha256(b'').hexdigest())
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('UPDATE samples SET value = 4.0 WHERE id = 1')
            db.execute("INSERT INTO samples VALUES (99, 9, 1, 'new')")
        self.assertNotEqual(before['fact'], self.read(self.select())['fact'])
        self.assertNotEqual(empty['fact'], self.read(empty_selector)['fact'])

    def test_sql_canonical_value_and_multiset_preserve_duplicates_and_types(self):
        self.database()
        first = self.read(self.select())
        expected = [json.dumps([adapters._typed(row['id']), adapters._typed(row['value'])],
                               ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
                    for row in first['value']]
        self.assertEqual(expected, sorted(expected))
        self.assertEqual(first['fact']['rows_sha256'], hashlib.sha256(b'\n'.join(expected)).hexdigest())
        self.assertEqual(first['value'].count({'id': 1, 'value': 2.5}), 2)
        with sqlite3.connect(self.root / 'data.db') as db:
            rows = db.execute('SELECT * FROM samples').fetchall()
            db.execute('DELETE FROM samples')
            db.executemany('INSERT INTO samples VALUES (?, ?, ?, ?)', reversed(rows))
        self.assertEqual(first['value'], self.read(self.select())['value'])
        self.assertEqual(first['fact'], self.read(self.select())['fact'])
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('CREATE TABLE typed (value, selected INTEGER)')
            db.executemany('INSERT INTO typed VALUES (?, 1)', [(1,), (1.0,), ('1',), (None,)])
        typed = self.read(self.select(table='typed', columns=['value'], where_eq={'selected': 1}))
        self.assertEqual({type(row['value']) for row in typed['value']}, {int, float, str, type(None)})

    def test_sql_null_predicate_and_selector_copy(self):
        self.database()
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('INSERT INTO samples VALUES (9, NULL, NULL, NULL)')
        selector = self.select(columns=['id', 'value'], where_eq={'included': None})
        result = self.read(selector)
        self.assertEqual(result['value'], [{'id': 9, 'value': None}])
        selector['columns'].append('note')
        selector['where_eq']['included'] = 1
        self.assertEqual(result['selector']['columns'], ['id', 'value'])
        self.assertEqual(result['selector']['where_eq'], {'included': None})

    def test_sql_missing_database_table_and_column_are_errors(self):
        with self.assertRaisesRegex(tools.ResourceError, 'database is missing'):
            self.read(self.select())
        self.database()
        for selector in (self.select(table='missing'), self.select(columns=['nonexistent']),
                         self.select(where_eq={'nonexistent': 1})):
            with self.subTest(selector=selector), self.assertRaisesRegex(tools.ResourceError, 'missing'):
                self.read(selector)

    def test_sql_refuses_views_generated_columns_blobs_and_nonfinite(self):
        self.database()
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('CREATE VIEW aview AS SELECT * FROM samples')
            db.execute('CREATE TABLE generated (a INTEGER, b INTEGER GENERATED ALWAYS AS (a * 2))')
            db.execute('CREATE TABLE blobs (value BLOB)')
            db.execute("INSERT INTO blobs VALUES (x'00')")
            db.execute('CREATE TABLE nonfinite (value REAL)')
            db.execute('INSERT INTO nonfinite VALUES (?)', (float('inf'),))
        for table, columns in [('aview', ['id']), ('generated', ['a']), ('blobs', ['value']), ('nonfinite', ['value'])]:
            with self.subTest(table=table), self.assertRaises(tools.ResourceError):
                self.read(self.select(table=table, columns=columns, where_eq={}))

    def test_sql_is_readonly_and_live_sidecars_rejected(self):
        self.database()
        before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.root.iterdir()}
        self.read(self.select())
        self.assertEqual(before, {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.root.iterdir()})
        db = sqlite3.connect(self.root / 'live.db')
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE samples (id INTEGER, value REAL, included INTEGER)')
            db.commit()
            self.assertTrue((self.root / 'live.db-wal').exists())
            state = {path.name: path.read_bytes() for path in self.root.iterdir()}
            with self.assertRaisesRegex(tools.ResourceError, 'sidecar'):
                self.read(self.select(path='live.db'))
            self.assertEqual(state, {path.name: path.read_bytes() for path in self.root.iterdir()})
        finally:
            db.close()

    def test_sql_closed_wal_header_rejected_before_connect_no_side_effect(self):
        with sqlite3.connect(self.root / 'data.db') as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE samples (id INTEGER, value REAL, included INTEGER)')
        db.close()
        self.assertEqual({path.name for path in self.root.iterdir()}, {'data.db'})
        before = (self.root / 'data.db').read_bytes()
        with patch.object(tools.sqlite3, 'connect', side_effect=AssertionError('must reject before opening')):
            with self.assertRaisesRegex(tools.ResourceError, 'WAL header rejected'):
                self.read(self.select())
        self.assertEqual(before, (self.root / 'data.db').read_bytes())
        self.assertEqual({path.name for path in self.root.iterdir()}, {'data.db'})

    def test_limits_fail_instead_of_truncating_and_cannot_expand(self):
        self.database()
        for limits, message in [({'sql_rows': 2}, 'sql_rows'),
                                ({'sql_serialized_bytes': 1}, 'sql_serialized_bytes'),
                                ({'sql_metadata_rows': 0}, 'sql_metadata_rows'),
                                ({'files': 1}, 'files')]:
            with self.subTest(limits=limits), self.assertRaisesRegex(tools.ResourceError, message):
                self.read(self.select(), limits=limits)
        (self.root / 'input.txt').write_text('abc')
        with self.assertRaisesRegex(tools.ResourceError, 'file_bytes'):
            self.read({'kind': 'file', 'path': 'input.txt'}, limits={'file_bytes': 2})
        with self.assertRaisesRegex(tools.ResourceError, 'env_bytes'):
            self.read({'kind': 'env', 'name': 'MODE'}, environment={'MODE': 'α'}, limits={'env_bytes': 1})
        with self.assertRaisesRegex(tools.ResourceError, 'directory_entries'):
            self.read({'kind': 'directory_members', 'path': '.', 'pattern': '*'}, limits={'directory_entries': 0})
        with self.assertRaisesRegex(tools.ResourceError, 'hard bounds'):
            self.read({'kind': 'file', 'path': 'input.txt'}, limits={'files': 129})
        self.assertEqual(set(tools.HARD_LIMITS), set(tools.LIMIT_COUNTERS))

    def test_sql_vm_budget_limits_empty_result_scan(self):
        self.database()
        with sqlite3.connect(self.root / 'data.db') as db:
            db.executemany("INSERT INTO samples VALUES (?, 1, 0, 'scan')", ((n,) for n in range(2000)))
        with self.assertRaisesRegex(tools.ResourceError, 'sql_vm_callbacks'):
            self.read(self.select(where_eq={'id': -1}), limits={'sql_vm_callbacks': 0})

    def test_selectors_unsupported_types_and_injections_are_explicit_errors(self):
        cases = [
            {'kind': 'python'}, {'kind': 'file', 'path': '../escape'},
            {'kind': 'file', 'path': '/absolute'},
            self.select(table='samples;DROP TABLE samples'),
            self.select(columns=['rowid']), self.select(columns=['id', 'ID']),
            self.select(where_eq={'included': True}),
            self.select(where_eq={'included': float('nan')}),
            self.select(where_eq={'included': float('inf')}),
            self.select(where_eq={'included': 2 ** 63}),
            self.select(where_eq={'included': b'blob'}),
            self.select(columns=[]), self.select(columns=['id'], extra='bad'),
        ]
        for selector in cases:
            with self.subTest(selector=selector), self.assertRaises(tools.ResourceError):
                self.read(selector)
        with self.assertRaisesRegex(tools.ResourceError, 'hmac_key'):
            self.read({'kind': 'env', 'name': 'MODE'}, hmac_key=b'short')

    def test_permissions_symlinks_and_read_race_do_not_become_missing(self):
        target = self.root / 'input.txt'
        target.write_bytes(b'abc')
        selector = {'kind': 'file', 'path': 'input.txt'}
        with patch.object(adapters.os, 'open', side_effect=PermissionError(errno.EACCES, 'denied')):
            with self.assertRaises(PermissionError):
                self.read(selector)
        (self.root / 'alias.txt').symlink_to(target)
        with self.assertRaisesRegex(tools.ResourceError, 'symbolic'):
            self.read({'kind': 'file', 'path': 'alias.txt'})
        original = adapters.os.read
        changed = False

        def mutate(fd, count):
            nonlocal changed
            body = original(fd, count)
            if not changed:
                changed = True
                target.write_bytes(b'longer mutated file')
            return body

        with patch.object(adapters.os, 'read', side_effect=mutate):
            with self.assertRaisesRegex(tools.ResourceError, 'changed during read'):
                self.read(selector)


if __name__ == '__main__':
    unittest.main()
