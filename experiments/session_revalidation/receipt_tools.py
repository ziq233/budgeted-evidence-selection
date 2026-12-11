"""Read-only tools returning a value and a receipt for that exact observation.

These tools establish dependency observations only when a consumer calls them.
They do not intercept arbitrary Python reads or certify unobserved dependencies.
The explicit local workspace must remain quiescent while observed; ordinary
before/after checks do not provide an adversarial or multi-resource atomicity
guarantee. SQLite selectors certify returned projections, not entire tables.
"""
from __future__ import annotations

from collections.abc import Mapping
import fnmatch
import hashlib
import hmac
import json
import math
import re
import sqlite3

from experiments.session_revalidation.resource_adapters import (
    ResourceError, _Reader, _canonical, _sha, _typed,
)


HARD_LIMITS = {
    'files': 128, 'file_bytes': 8 * 1024 * 1024,
    'directory_entries': 256, 'env_bytes': 65536,
    'sql_rows': 1000, 'sql_serialized_bytes': 1024 * 1024,
    'sql_metadata_rows': 256, 'sql_vm_callbacks': 2000,
}
# Bound name -> measured counter, used by callers for aggregate budgets.
LIMIT_COUNTERS = {name: ('file_reads' if name == 'files' else name)
                  for name in HARD_LIMITS}
SQL_VM_INTERVAL = 1000
SCHEMAS = {
    'file': {'kind', 'path'},
    'directory_members': {'kind', 'path', 'pattern'},
    'env': {'kind', 'name'},
    'sqlite_select': {'kind', 'path', 'table', 'columns', 'where_eq'},
}
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,63}\Z', re.ASCII)
_ROWID_ALIASES = {'rowid', '_rowid_', 'oid'}


class _ReceiptReader(_Reader):
    def __init__(self, workspace, limits):
        chosen = HARD_LIMITS.copy()
        if limits is not None:
            if not isinstance(limits, Mapping) or set(limits) - set(chosen):
                raise ResourceError('unknown receipt limits')
            for key, value in limits.items():
                if type(value) is not int or not 0 <= value <= chosen[key]:
                    raise ResourceError('limits may only lower nonnegative hard bounds')
                chosen[key] = value
        # Reuse audited path/read accounting without changing the old module.
        shared = {key: value for key, value in chosen.items()
                  if key not in {'sql_metadata_rows', 'sql_vm_callbacks'}}
        super().__init__(workspace, shared)
        self.limits = chosen
        self.cost = {
            'file_reads': 0, 'file_bytes': 0, 'directory_entries': 0,
            'env_queries': 0, 'env_bytes': 0, 'sql_rows': 0,
            'sql_serialized_bytes': 0, 'sql_metadata_rows': 0,
            'sql_vm_callbacks': 0,
        }


def _identifier(value, *, table=False):
    if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
        raise ResourceError('SQL identifiers must be ASCII names of 1 to 64 characters')
    if value.lower() in _ROWID_ALIASES or (table and value.lower().startswith('sqlite_')):
        raise ResourceError('SQLite internal names and rowid aliases are unsupported')


def _scalar(value):
    if value is None:
        return
    if type(value) is int and -(2 ** 63) <= value < 2 ** 63:
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is str:
        try:
            encoded = value.encode('utf-8')
        except UnicodeEncodeError:
            raise ResourceError('SQLite text must be valid UTF-8') from None
        if len(encoded) <= 65536:
            return
    raise ResourceError('SQLite values must be bounded finite text, integer, real, or null scalars')


def _selector(value, reader):
    if type(value) is not dict or value.get('kind') not in SCHEMAS or set(value) != SCHEMAS[value['kind']]:
        raise ResourceError('unsupported selector kind or schema')
    kind = value['kind']
    if 'path' in value:
        reader.path(value['path'])
    if kind == 'directory_members':
        pattern = value['pattern']
        if type(pattern) is not str or not pattern or '/' in pattern or '\\' in pattern or '\x00' in pattern:
            raise ResourceError('directory pattern must be one filename segment')
    elif kind == 'env':
        name = value['name']
        if type(name) is not str or not name or '=' in name or '\x00' in name:
            raise ResourceError('invalid environment variable name')
    elif kind == 'sqlite_select':
        _identifier(value['table'], table=True)
        columns = value['columns']
        predicates = value['where_eq']
        if type(columns) is not list or not 1 <= len(columns) <= 16:
            raise ResourceError('SQL columns must contain 1 to 16 names')
        for column in columns:
            _identifier(column)
        if len({column.lower() for column in columns}) != len(columns):
            raise ResourceError('SQL columns must be unique')
        if type(predicates) is not dict or len(predicates) > 8:
            raise ResourceError('SQL equality predicates must contain at most 8 named values')
        for name, scalar in predicates.items():
            _identifier(name)
            _scalar(scalar)
        if len({column.lower() for column in predicates}) != len(predicates):
            raise ResourceError('SQL predicate names must be unique')
    # Deep copy severs mutable caller aliases. No default stringification.
    return json.loads(_canonical(value))


def _metadata(reader, cursor):
    rows = []
    for row in cursor:
        reader.add('sql_metadata_rows', 1, 'sql_metadata_rows')
        rows.append(row)
    return rows


def _sqlite_select(reader, selector):
    raw, table = selector['path'], selector['table']
    reader.no_sidecars(raw)
    before = reader.regular_bytes(raw)
    if before is None:
        raise ResourceError('selected SQLite database is missing')
    if len(before) < 100 or before[:16] != b'SQLite format 3\x00':
        raise sqlite3.DatabaseError('invalid SQLite database header')
    # Even a closed WAL database can create sidecars when opened read-only.
    if before[18:20] != b'\x01\x01':
        raise ResourceError('only rollback-journal SQLite format is supported; WAL header rejected')
    connection = sqlite3.connect(reader.path(raw).as_uri() + '?mode=ro', uri=True, timeout=0)
    vm_exceeded = False

    def progress():
        nonlocal vm_exceeded
        if reader.cost['sql_vm_callbacks'] >= reader.limits['sql_vm_callbacks']:
            vm_exceeded = True
            return 1
        reader.add('sql_vm_callbacks', 1, 'sql_vm_callbacks')
        return 0

    connection.set_progress_handler(progress, SQL_VM_INTERVAL)
    try:
        connection.execute('PRAGMA query_only=ON')
        connection.execute('PRAGMA trusted_schema=OFF')
        connection.execute('BEGIN')
        schema = _metadata(reader, connection.execute(
            'SELECT type, sql FROM sqlite_schema WHERE name = ?', (table,)))
        if not schema:
            raise ResourceError('selected SQLite table is missing')
        if len(schema) != 1 or schema[0][0] != 'table' or schema[0][1] is None or re.match(r'\s*CREATE\s+VIRTUAL\s+TABLE\b', schema[0][1], re.I):
            raise ResourceError('only ordinary SQLite tables are supported')
        table_list = _metadata(reader, connection.execute('PRAGMA table_list'))
        kinds = [row[2] for row in table_list if row[0] == 'main' and row[1] == table]
        if kinds != ['table']:
            raise ResourceError('SQLite virtual/shadow tables or unsupported table_list are not permitted')
        quoted_table = '"' + table + '"'
        metadata = _metadata(reader, connection.execute('PRAGMA table_xinfo(' + quoted_table + ')'))
        if not metadata or any(row[6] != 0 for row in metadata):
            raise ResourceError('generated or hidden SQLite columns are unsupported')
        known = {row[1] for row in metadata}
        requested = set(selector['columns']) | set(selector['where_eq'])
        if not requested <= known:
            raise ResourceError('selected SQLite column is missing or has a different spelling')
        names = sorted(selector['where_eq'])
        # IS ? includes null observations; it is deliberately not free SQL.
        statement = 'SELECT ' + ','.join('"' + column + '"' for column in selector['columns']) + ' FROM ' + quoted_table
        if names:
            statement += ' WHERE ' + ' AND '.join('"' + name + '" IS ?' for name in names)
        rows = []
        for values in connection.execute(statement, tuple(selector['where_eq'][name] for name in names)):
            reader.add('sql_rows', 1, 'sql_rows')
            for value in values:
                _scalar(value)
            encoded = _canonical([_typed(value) for value in values])
            reader.add('sql_serialized_bytes', len(encoded) + 1, 'sql_serialized_bytes')
            rows.append((encoded, values))
        # Return exactly the same canonical order that the receipt hashes.
        rows.sort(key=lambda row: row[0])
        value = [dict(zip(selector['columns'], values)) for _, values in rows]
        fact = {'kind': 'sqlite_select', 'rows': len(rows),
                'rows_sha256': _sha(b'\n'.join(encoded for encoded, _ in rows))}
        connection.execute('ROLLBACK')
    except sqlite3.OperationalError:
        if vm_exceeded:
            raise ResourceError('resource budget exceeded: sql_vm_callbacks') from None
        raise
    finally:
        connection.close()
    reader.no_sidecars(raw)
    after = reader.regular_bytes(raw)
    reader.no_sidecars(raw)
    if after is None or before != after:
        raise ResourceError('SQLite main file changed during observation')
    return fact, value


def observe(workspace, selector, *, environment, hmac_key, limits=None):
    """Return one exact observed value plus a persistable fact and local cost.

    Environment plaintext is returned only in ``value`` for the immediate
    consumer. Persist ``selector``/``fact``, never the entire observation.
    An unchanged fact means this selector would return an equivalent value;
    it makes no claim about unobserved inputs or broader task correctness.
    """
    reader = _ReceiptReader(workspace, limits)
    if not isinstance(environment, Mapping):
        raise ResourceError('environment must be an explicit Mapping')
    if type(hmac_key) is not bytes or len(hmac_key) < 32:
        raise ResourceError('hmac_key must contain at least 32 bytes')
    selector = _selector(selector, reader)
    kind = selector['kind']
    if kind == 'file':
        body = reader.regular_bytes(selector['path'])
        value = None if body is None else body.decode('utf-8', errors='strict')
        fact = {'kind': kind, 'exists': body is not None}
        if body is not None:
            fact.update(sha256=_sha(body), bytes=len(body))
    elif kind == 'directory_members':
        entries = reader.entries(selector['path'])
        value = None if entries is None else [entry for entry in entries if fnmatch.fnmatchcase(entry['name'], selector['pattern'])]
        fact = {'kind': kind, 'exists': value is not None}
        if value is not None:
            # Keep caller mutations to the returned list away from the fact.
            fact['members'] = json.loads(_canonical(value))
    elif kind == 'env':
        reader.add('env_queries', 1)
        try:
            value = environment[selector['name']]
        except KeyError:
            value = None
            fact = {'kind': kind, 'present': False}
        else:
            if type(value) is not str:
                raise ResourceError('declared environment values must be text')
            if len(value) > reader.limits['env_bytes']:
                raise ResourceError('resource budget exceeded: env_bytes')
            try:
                body = value.encode('utf-8')
            except UnicodeEncodeError:
                raise ResourceError('declared environment value is not valid UTF-8 text') from None
            reader.add('env_bytes', len(body), 'env_bytes')
            fact = {'kind': kind, 'present': True,
                    'hmac_sha256': hmac.new(hmac_key, _canonical([selector['name'], value]), hashlib.sha256).hexdigest()}
    elif kind == 'sqlite_select':
        fact, value = _sqlite_select(reader, selector)
    else:
        raise AssertionError('validated kind unreachable')
    return {'selector': selector, 'fact': fact, 'value': value,
            'cost': reader.cost,
            'provenance': {
                'workspace': str(reader.root), 'limits': reader.limits,
                'physical_io_measured': False,
                'sql_vm_interval': SQL_VM_INTERVAL,
                'sql_io_accounting': 'selected rows and serialization; main-file validation bytes counted as file_bytes; physical SQL reads unmeasured',
                'sql_semantics': 'ordinary-table named projection with AND IS predicates; returned rows canonically sorted as a typed multiset; duplicates retained; schema outside projection not certified',
                'directory_semantics': 'direct matched names/types sorted by name; child contents require separate reads',
                'concurrency_semantics': 'quiescent local scope required; before/after checks are not atomic under adversarial changes',
            }}
