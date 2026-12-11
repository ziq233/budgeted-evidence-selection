"""Bounded read-only semantic snapshots for explicitly declared local resources.

This module does not discover dependencies, import business packages, or call a
model. A successful fact certifies only the named selector, not the whole local
machine. Directory facts cover names/types, package facts cover distribution
metadata, and SQLite facts cover one ordinary table's schema and multiset of
rows. Physical disk/SQLite I/O is not measured. The explicit local scope must
be quiescent while sampled: before/after checks detect ordinary races but are
not an atomic snapshot or proof of no side effects under adversarial changes.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping
from email.parser import Parser
from email.policy import default
import errno
import fnmatch
import hashlib
import hmac
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import subprocess
import time


HARD_LIMITS = {'resources': 32, 'files': 128, 'file_bytes': 8 * 1024 * 1024,
               'directory_entries': 256, 'env_bytes': 65536, 'sql_rows': 1000,
               'sql_serialized_bytes': 1024 * 1024}
SCHEMAS = {'file': {'id', 'kind', 'path'},
           'directory_members': {'id', 'kind', 'path', 'pattern'},
           'env': {'id', 'kind', 'name'}, 'python': {'id', 'kind'},
           'package': {'id', 'kind', 'name'},
           'sqlite_table': {'id', 'kind', 'path', 'table'}}
PROBE = """import json, platform, sys
print(json.dumps({'version': list(sys.version_info[:3]),
 'implementation': sys.implementation.name, 'os': sys.platform,
 'machine': platform.machine(), 'cache_tag': sys.implementation.cache_tag},
 sort_keys=True, separators=(',', ':')))
"""


class ResourceError(ValueError):
    """Unsupported input, budget breach, or unstable resource; never a fallback."""


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _signature(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size,
            st.st_mtime_ns, st.st_ctime_ns)


def _distribution_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?', value):
        raise ResourceError('invalid distribution name')
    return re.sub(r'[-_.]+', '-', value).lower()


class _Reader:
    def __init__(self, workspace, limits):
        self.root = Path(workspace).resolve(strict=True)
        if not self.root.is_dir():
            raise ResourceError('workspace is not a directory')
        self.limits = HARD_LIMITS.copy()
        if limits is not None:
            if not isinstance(limits, Mapping) or set(limits) - set(HARD_LIMITS):
                raise ResourceError('unknown limits')
            for key, value in limits.items():
                if type(value) is not int or not 0 <= value <= HARD_LIMITS[key]:
                    raise ResourceError('limits may only lower nonnegative hard bounds')
                self.limits[key] = value
        self.cost = {'file_reads': 0, 'file_bytes': 0, 'directory_entries': 0,
                     'env_queries': 0, 'env_bytes': 0, 'probe_calls': 0, 'package_metadata': 0, 'package_queries': 0,
                     'sql_rows': 0, 'sql_serialized_bytes': 0}

    def add(self, counter, amount, bound=None):
        if bound is not None and self.cost[counter] + amount > self.limits[bound]:
            raise ResourceError('resource budget exceeded: ' + bound)
        self.cost[counter] += amount

    def path(self, raw):
        if not isinstance(raw, str) or not raw or '\x00' in raw or '\\' in raw:
            raise ResourceError('path must be canonical workspace-relative POSIX text')
        p = PurePosixPath(raw)
        if p.is_absolute() or '..' in p.parts or str(p) != raw:
            raise ResourceError('path must be canonical workspace-relative POSIX text')
        result = self.root
        for part in p.parts:
            result = result / part
            try:
                st = result.lstat()
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    continue
                raise
            if stat.S_ISLNK(st.st_mode):
                raise ResourceError('symbolic links are unsupported')
        return result

    def lstat(self, path):
        try:
            st = path.lstat()
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return None
            raise
        if stat.S_ISLNK(st.st_mode):
            raise ResourceError('symbolic links are unsupported')
        return st

    def regular_bytes(self, raw):
        path = self.path(raw)
        before = self.lstat(path)
        if before is None:
            return None
        if not stat.S_ISREG(before.st_mode):
            raise ResourceError('expected regular file')
        self.add('file_reads', 1, 'files')
        # Reject oversized files before reading; the limit also covers all reads.
        if self.cost['file_bytes'] + before.st_size > self.limits['file_bytes']:
            raise ResourceError('resource budget exceeded: file_bytes')
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(path, flags)
        try:
            opened = os.fstat(fd)
            if _signature(opened) != _signature(before):
                raise ResourceError('file changed before open')
            chunks = []
            while True:
                remaining = self.limits['file_bytes'] - self.cost['file_bytes']
                chunk = os.read(fd, min(65536, remaining + 1))
                if not chunk:
                    break
                self.add('file_bytes', len(chunk), 'file_bytes')
                chunks.append(chunk)
            after_fd = os.fstat(fd)
        finally:
            os.close(fd)
        after_path = self.lstat(path)
        if after_path is None or _signature(before) != _signature(after_fd) or _signature(before) != _signature(after_path):
            raise ResourceError('file changed during read')
        return b''.join(chunks)

    def entries(self, raw):
        path = self.path(raw)
        before = self.lstat(path)
        if before is None:
            return None
        if not stat.S_ISDIR(before.st_mode):
            raise ResourceError('expected directory')
        output = []
        with os.scandir(path) as iterator:
            for entry in iterator:
                self.add('directory_entries', 1, 'directory_entries')
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    raise ResourceError('symbolic directory members are unsupported')
                if stat.S_ISREG(st.st_mode):
                    kind = 'file'
                elif stat.S_ISDIR(st.st_mode):
                    kind = 'directory'
                else:
                    raise ResourceError('special directory members are unsupported')
                output.append({'name': entry.name, 'type': kind})
        after = self.lstat(path)
        if after is None or _signature(before) != _signature(after):
            raise ResourceError('directory changed during enumeration')
        return sorted(output, key=lambda row: row['name'])

    def no_sidecars(self, raw):
        for suffix in ('-wal', '-shm', '-journal'):
            if self.lstat(self.path(raw + suffix)) is not None:
                raise ResourceError('SQLite sidecar exists; checkpointing is not permitted')


def _typed(value):
    if value is None:
        return ['null']
    if type(value) is int:
        return ['integer', str(value)]
    if type(value) is float:
        return ['real', value.hex()]
    if type(value) is str:
        return ['text', value]
    if type(value) is bytes:
        return ['blob', base64.b64encode(value).decode('ascii')]
    raise ResourceError('unsupported SQLite value type')


def _sqlite(reader, resource):
    raw, table = resource['path'], resource['table']
    if not isinstance(table, str) or not table or '\x00' in table or table.lower().startswith('sqlite_'):
        raise ResourceError('invalid ordinary SQLite table name')
    reader.no_sidecars(raw)
    before = reader.regular_bytes(raw)
    if before is None:
        reader.no_sidecars(raw)
        return {'kind': 'sqlite_table', 'exists': False}
    # A closed WAL database may have no sidecars yet. Opening it mode=ro can
    # create -shm/-wal, so reject WAL format from the main header first.
    if len(before) < 100 or before[:16] != b'SQLite format 3\x00':
        raise sqlite3.DatabaseError('invalid SQLite database header')
    if before[18:20] != b'\x01\x01':
        raise ResourceError('only rollback-journal SQLite format is supported; WAL header rejected')
    path = reader.path(raw)
    # mode=ro prevents creation, query_only prevents writes on this connection.
    connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=0)
    try:
        connection.execute('PRAGMA query_only=ON')
        connection.execute('PRAGMA trusted_schema=OFF')
        connection.execute('BEGIN')
        schema = connection.execute('SELECT type, name, tbl_name, sql FROM sqlite_schema WHERE name = ?', (table,)).fetchall()
        if not schema:
            fact = {'kind': 'sqlite_table', 'exists': False}
        else:
            if len(schema) != 1 or schema[0][0] != 'table' or schema[0][3] is None or re.match(r'\s*CREATE\s+VIRTUAL\s+TABLE\b', schema[0][3], re.I):
                raise ResourceError('only ordinary SQLite tables are supported')
            table_kinds = [row[2] for row in connection.execute('PRAGMA table_list') if row[0] == 'main' and row[1] == table]
            if table_kinds != ['table']:
                raise ResourceError('SQLite virtual/shadow tables or unsupported table_list are not permitted')
            quoted = '"' + table.replace('"', '""') + '"'
            columns = connection.execute('PRAGMA table_xinfo(' + quoted + ')').fetchall()
            if not columns or any(row[6] != 0 for row in columns):
                raise ResourceError('generated or hidden SQLite columns are unsupported')
            rows = []
            cursor = connection.execute('SELECT * FROM ' + quoted)
            for values in cursor:
                reader.add('sql_rows', 1, 'sql_rows')
                encoded = _canonical([_typed(value) for value in values])
                # Delimiter is included in the serialized byte budget.
                reader.add('sql_serialized_bytes', len(encoded) + 1, 'sql_serialized_bytes')
                rows.append(encoded)
            rows.sort()  # multiset: ordering ignored; duplicates preserved.
            fact = {'kind': 'sqlite_table', 'exists': True,
                    'schema_sha256': _sha(_canonical({'sql': schema[0][3], 'columns': columns})),
                    'rows_sha256': _sha(b'\n'.join(rows)), 'rows': len(rows)}
        connection.execute('ROLLBACK')
    finally:
        connection.close()
    reader.no_sidecars(raw)
    after = reader.regular_bytes(raw)
    reader.no_sidecars(raw)
    if after is None or _sha(before) != _sha(after):
        raise ResourceError('SQLite main file changed during snapshot')
    return fact


def snapshot(workspace, resources, *, python, environment, package_roots, hmac_key, limits=None):
    """Sample declared resources once; errors and unsupported types propagate.

    ``package_roots`` are explicit workspace-relative metadata search scopes.
    ``environment`` is queried only for declared names. ``hmac_key`` is required
    even for no env resources, so accidental later use cannot weaken privacy.
    Interpreter location is provenance only, not semantic identity.
    """
    started = time.monotonic()
    reader = _Reader(workspace, limits)
    if not isinstance(resources, list) or len(resources) > reader.limits['resources']:
        raise ResourceError('resources must be a bounded list')
    if not isinstance(environment, Mapping):
        raise ResourceError('environment must be an explicit Mapping')
    if not isinstance(hmac_key, bytes) or len(hmac_key) < 32:
        raise ResourceError('hmac_key must contain at least 32 bytes')
    if not isinstance(package_roots, (list, tuple)) or len(package_roots) != len(set(package_roots)):
        raise ResourceError('package_roots must be a unique explicit list')
    for root in package_roots:
        reader.path(root)
    identifiers = set()
    # Reject the whole specification before any resource reads or subprocesses.
    for resource in resources:
        if not isinstance(resource, dict) or resource.get('kind') not in SCHEMAS or set(resource) != SCHEMAS[resource['kind']]:
            raise ResourceError('unsupported resource kind or schema')
        identifier = resource['id']
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ResourceError('resource ids must be nonempty and unique')
        identifiers.add(identifier)
        if 'path' in resource:
            reader.path(resource['path'])
        if resource['kind'] == 'directory_members':
            pattern = resource['pattern']
            if not isinstance(pattern, str) or not pattern or '/' in pattern or '\\' in pattern or '\x00' in pattern:
                raise ResourceError('directory pattern must be one filename segment')
        if resource['kind'] == 'env':
            name = resource['name']
            if not isinstance(name, str) or not name or '=' in name or '\x00' in name:
                raise ResourceError('invalid environment variable name')
        if resource['kind'] == 'package':
            _distribution_name(resource['name'])
    facts, locations = {}, {}
    python_fact = None
    package_catalog = None
    for resource in resources:
        kind, identifier = resource['kind'], resource['id']
        if kind == 'file':
            body = reader.regular_bytes(resource['path'])
            fact = {'kind': kind, 'exists': body is not None}
            if body is not None:
                fact.update(sha256=_sha(body), bytes=len(body))
        elif kind == 'directory_members':
            entries = reader.entries(resource['path'])
            fact = {'kind': kind, 'exists': entries is not None}
            if entries is not None:
                fact['members'] = [entry for entry in entries if fnmatch.fnmatchcase(entry['name'], resource['pattern'])]
        elif kind == 'env':
            reader.add('env_queries', 1)
            try:
                value = environment[resource['name']]
            except KeyError:
                fact = {'kind': kind, 'present': False}
            else:
                if not isinstance(value, str):
                    raise ResourceError('declared environment values must be text')
                if len(value) > reader.limits['env_bytes'] - reader.cost['env_bytes']:
                    raise ResourceError('resource budget exceeded: env_bytes')
                try:
                    value_bytes = value.encode('utf-8')
                except UnicodeEncodeError:
                    raise ResourceError('declared environment value is not valid UTF-8 text') from None
                reader.add('env_bytes', len(value_bytes), 'env_bytes')
                digest = hmac.new(hmac_key, _canonical([resource['name'], value]), hashlib.sha256).hexdigest()
                fact = {'kind': kind, 'present': True, 'hmac_sha256': digest}
        elif kind == 'python':
            if python_fact is None:
                executable = Path(python).resolve(strict=True)
                if not executable.is_file():
                    raise ResourceError('python executable must be a regular file')
                reader.add('probe_calls', 1)
                result = subprocess.run([str(executable), '-I', '-S', '-B', '-c', PROBE],
                                        cwd=reader.root, env={}, stdin=subprocess.DEVNULL,
                                        capture_output=True, text=True, timeout=10, check=True)
                if result.stderr:
                    raise ResourceError('fixed Python probe wrote stderr')
                value = json.loads(result.stdout)
                if set(value) != {'version', 'implementation', 'os', 'machine', 'cache_tag'} or not isinstance(value['version'], list) or len(value['version']) != 3 or any(type(v) is not int for v in value['version']) or any(not isinstance(value[k], str) for k in ('implementation', 'os', 'machine', 'cache_tag')):
                    raise ResourceError('invalid fixed Python probe response')
                python_fact = {'kind': kind, **value}
                locations['python_executable'] = str(executable)
                locations['python_probe_flags'] = ['-I', '-S', '-B']
            fact = python_fact.copy()
        elif kind == 'package':
            reader.add('package_queries', 1)
            if package_catalog is None:
                package_catalog = {}
                metadata_paths = []
                for root in package_roots:
                    entries = reader.entries(root)
                    if entries is None:
                        raise ResourceError('explicit package root does not exist')
                    for entry in entries:
                        if not entry['name'].endswith('.dist-info'):
                            continue
                        if entry['type'] != 'directory':
                            raise ResourceError('dist-info must be a directory')
                        metadata = (PurePosixPath(root) / entry['name'] / 'METADATA').as_posix()
                        body = reader.regular_bytes(metadata)
                        if body is None:
                            raise ResourceError('distribution METADATA missing')
                        reader.add('package_metadata', 1)
                        parsed = Parser(policy=default).parsestr(body.decode('utf-8', errors='strict'))
                        names, versions = parsed.get_all('Name', []), parsed.get_all('Version', [])
                        if parsed.defects or len(names) != 1 or len(versions) != 1:
                            raise ResourceError('malformed distribution metadata')
                        name = _distribution_name(str(names[0]))
                        version = str(versions[0])
                        if not re.fullmatch(r'v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?[0-9]*)?(?:(?:-[0-9]+)|(?:[-_.]?(?:post|rev|r)[-_.]?[0-9]*))?(?:[-_.]?dev[-_.]?[0-9]*)?(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?', version, re.I):
                            raise ResourceError('invalid distribution version')
                        if name in package_catalog:
                            raise ResourceError('duplicate distribution in explicit package scope')
                        package_catalog[name] = version
                        metadata_paths.append(metadata)
                locations['package_metadata_paths'] = sorted(metadata_paths)
            name = _distribution_name(resource['name'])
            fact = {'kind': kind, 'exists': name in package_catalog, 'name': name}
            if name in package_catalog:
                fact['version'] = package_catalog[name]
        elif kind == 'sqlite_table':
            fact = _sqlite(reader, resource)
        else:
            raise AssertionError('validated resource kind unreachable')
        facts[identifier] = fact
    return {'facts': facts, 'cost': {**reader.cost, 'elapsed_seconds': time.monotonic() - started},
            'provenance': {'workspace': str(reader.root), **locations,
                'limits': reader.limits, 'physical_io_measured': False,
                'sql_io_accounting': 'logical rows and serialization only; main-file validation bytes counted as file_bytes',
                'directory_semantics': 'sorted direct matched names and types; member content not certified',
                'package_semantics': 'all direct dist-info metadata within explicit roots; importability and code contents not certified',
                'concurrency_semantics': 'quiescent explicit local scope required; before/after checks detect ordinary changes, not adversarial atomicity or side-effect freedom',
                'sqlite_semantics': 'ordinary table schema and typed row multiset; row order ignored'}}
