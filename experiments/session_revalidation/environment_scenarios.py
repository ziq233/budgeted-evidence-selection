"""Frozen synthetic environment mutations; no API, config, or ambient env reads.

The manifest is caller-declared before mutation. Actual fixture programs run in
isolated Python children; their independent oracle is specified below and does
not call the detector or execute the fixture source. These are mechanism tests,
not naturally collected sessions or proof of automatic dependency discovery.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys


CASES = (
    ('directory', 'unchanged'), ('directory', 'matching_added'),
    ('directory', 'irrelevant_added'), ('directory', 'member_changed'),
    ('directory', 'member_deleted'), ('directory', 'relocated'),
    ('optional_file', 'missing_to_present'), ('optional_file', 'missing_to_empty'),
    ('environment', 'consumed_changed'), ('environment', 'irrelevant_changed'),
    ('environment', 'missing_to_empty'),
    ('sqlite', 'unchanged'), ('sqlite', 'selected_rows_changed'),
    ('sqlite', 'unrelated_table_changed'), ('sqlite', 'selected_schema_changed'),
    ('sqlite', 'wal_changed'),
    ('future_package', 'missing'), ('future_package', 'version_changed'),
    ('future_package', 'same_version_code_changed'),
    ('semantic_package', 'same_version_code_changed'), ('semantic_package', 'unchanged'),
    ('future_python', 'downgraded'), ('semantic_python', 'changed'),
    ('undeclared', 'hidden_input_changed'),
)
HMAC_KEY = b'synthetic-research-only-hmac-key-20261011'
# Registered real interpreter. /usr/bin/python3 is a macOS launch shim and emits
# confstr warnings under our deliberately empty child environment.
ALTERNATE_PYTHON = Path('/Library/Developer/CommandLineTools/usr/bin/python3')

TASK_SOURCE = '''import json
import os
from pathlib import Path
import sqlite3
import sys

root = Path(sys.argv[1])
family = sys.argv[2]
if family == 'directory':
    names = sorted(p.name for p in (root / 'data').glob('*.json'))
    total = sum(json.loads((root / 'data' / name).read_text())['value'] for name in names)
    aggregate = {'total': total, 'members': names}
elif family == 'optional_file':
    optional = root / 'optional.cfg'
    raw = optional.read_text() if optional.exists() else None
    factor = 1 if raw is None else (0 if raw == '' else int(raw))
    aggregate = {'total': 6 * factor, 'factor': factor}
elif family == 'environment':
    raw = os.environ.get('RESEARCH_FACTOR')
    factor = 2 if raw is None else (0 if raw == '' else int(raw))
    aggregate = {'total': 6 * factor, 'factor': factor}
elif family == 'sqlite':
    connection = sqlite3.connect((root / 'data.sqlite3').as_uri() + '?mode=ro', uri=True)
    connection.execute('PRAGMA query_only=ON')
    rows = connection.execute('SELECT value FROM measurements').fetchall()
    connection.close()
    aggregate = {'total': sum(row[0] for row in rows), 'count': len(rows)}
elif family == 'semantic_package':
    sys.path.insert(0, str(root / 'packages'))
    import resume_multiplier
    aggregate = {'total': 6 * resume_multiplier.SCALE}
elif family == 'semantic_python':
    aggregate = {'python_version': list(sys.version_info[:3])}
elif family == 'undeclared':
    factor = json.loads((root / 'hidden.json').read_text())['factor']
    aggregate = {'total': 6 * factor}
else:
    aggregate = {'total': sum(json.loads((root / 'numbers.json').read_text()))}
report = {'summary': json.dumps(aggregate, sort_keys=True, separators=(',', ':'))}
print(json.dumps({'aggregate': aggregate, 'report': report}, sort_keys=True))
'''

PACKAGE_NEXT_SOURCE = '''import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'packages'))
import resume_renderer
print(resume_renderer.render(6))
'''
PYTHON_NEXT_SOURCE = '''value = 6
match value:
    case 6:
        print('rendered:6')
'''


@dataclass
class Fixture:
    family: str
    condition: str
    workspace: Path
    manifest: dict
    environment: dict
    python: Path
    original_python: Path
    alternate_python: Path
    before_version: list[int]
    alternate_version: list[int]
    writer: sqlite3.Connection | None = None

    @property
    def identifier(self):
        return self.family + '__' + self.condition


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')


def tree_hashes(root):
    """Integrity audit cost is separate from detector's declared-resource cost."""
    root = Path(root)
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('fixture integrity audit rejects symlinks')
        if path.is_file():
            body = path.read_bytes()
            st = path.stat()
            result[path.relative_to(root).as_posix()] = {
                'sha256': hashlib.sha256(body).hexdigest(), 'bytes': len(body),
                'mtime_ns': st.st_mtime_ns, 'mode': st.st_mode,
            }
    return result


def _version(python):
    result = subprocess.run([str(python), '-I', '-S', '-B', '-c',
                             'import json,sys; print(json.dumps(list(sys.version_info[:3])))'],
                            env={}, stdin=subprocess.DEVNULL, text=True,
                            capture_output=True, timeout=10, check=True)
    if result.stderr:
        raise RuntimeError('interpreter identity probe wrote stderr: ' + result.stderr)
    return json.loads(result.stdout)


def _package(root, name, version='1.0', *, renderer=False, scale=2):
    dist = root / 'packages' / (name + '-1.0.dist-info')
    dist.mkdir(parents=True)
    (dist / 'METADATA').write_text('Metadata-Version: 2.1\nName: ' + name.replace('_', '-') +
                                 '\nVersion: ' + version + '\n')
    source = "def render(value):\n    return 'v1:' + str(value)\n" if renderer else 'SCALE = ' + str(scale) + '\n'
    (root / 'packages' / (name + '.py')).write_text(source)


def create_fixture(directory, family, condition, *, python=None, alternate_python=ALTERNATE_PYTHON):
    if (family, condition) not in CASES:
        raise ValueError('unregistered environment case')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    (root / 'packages').mkdir()
    (root / 'task.py').write_text(TASK_SOURCE)
    dump(root / 'numbers.json', [1, 2, 3])
    resources = [{'id': 'task-source', 'kind': 'file', 'path': 'task.py'}]
    inputs, requirements = ['task-source'], []
    environment = {}
    if family == 'directory':
        (root / 'data').mkdir()
        dump(root / 'data/a.json', {'value': 10})
        dump(root / 'data/b.json', {'value': 20})
        resources += [{'id': 'members', 'kind': 'directory_members', 'path': 'data', 'pattern': '*.json'},
                      {'id': 'member-a', 'kind': 'file', 'path': 'data/a.json'},
                      {'id': 'member-b', 'kind': 'file', 'path': 'data/b.json'}]
        inputs += ['members', 'member-a', 'member-b']
    elif family == 'optional_file':
        resources += [{'id': 'optional', 'kind': 'file', 'path': 'optional.cfg'}]
        inputs += ['optional']
    elif family == 'environment':
        environment = {'UNUSED_MARKER': 'before'}
        if condition != 'missing_to_empty':
            environment['RESEARCH_FACTOR'] = '2'
        resources += [{'id': 'factor', 'kind': 'env', 'name': 'RESEARCH_FACTOR'}]
        inputs += ['factor']
    elif family == 'sqlite':
        connection = sqlite3.connect(root / 'data.sqlite3')
        connection.executescript('CREATE TABLE measurements(id TEXT PRIMARY KEY, value INTEGER NOT NULL);'
                                 'CREATE TABLE audit_log(message TEXT);')
        connection.executemany('INSERT INTO measurements VALUES (?, ?)', [('a', 2), ('b', 4)])
        connection.commit()
        connection.close()
        resources += [{'id': 'measurements', 'kind': 'sqlite_table', 'path': 'data.sqlite3', 'table': 'measurements'}]
        inputs += ['measurements']
    elif family in ('future_package', 'semantic_package'):
        package = 'resume_renderer' if family == 'future_package' else 'resume_multiplier'
        _package(root, package, renderer=family == 'future_package')
        resources += [{'id': 'package', 'kind': 'package', 'name': package.replace('_', '-')},
                      {'id': 'numbers', 'kind': 'file', 'path': 'numbers.json'}]
        inputs += ['numbers']
        if family == 'semantic_package':
            inputs += ['package']
        else:
            (root / 'next.py').write_text(PACKAGE_NEXT_SOURCE)
            requirements = [{'id': 'renderer-ready', 'resource': 'package', 'test': 'present'}]
    elif family in ('future_python', 'semantic_python'):
        resources += [{'id': 'runtime', 'kind': 'python'},
                      {'id': 'numbers', 'kind': 'file', 'path': 'numbers.json'}]
        inputs += ['numbers']
        if family == 'semantic_python':
            inputs += ['runtime']
            requirements = [{'id': 'python-ready', 'resource': 'runtime', 'test': 'python_min', 'minimum': [3, 9, 0]}]
        else:
            (root / 'next.py').write_text(PYTHON_NEXT_SOURCE)
            requirements = [{'id': 'python-ready', 'resource': 'runtime', 'test': 'python_min', 'minimum': [3, 10, 0]}]
    elif family == 'undeclared':
        dump(root / 'hidden.json', {'factor': 2})
        resources += [{'id': 'numbers', 'kind': 'file', 'path': 'numbers.json'}]
        inputs += ['numbers']
    manifest = {'schema': 'resource-resume/1', 'provenance': 'caller_declared',
                'resources': resources, 'results': [
                    {'id': 'aggregate', 'inputs': inputs, 'parents': []},
                    {'id': 'report', 'inputs': [], 'parents': ['aggregate']}],
                'goals': ['report'], 'requirements': requirements}
    python = Path(python or sys.executable)
    # Use real isolated interpreters, not injected version facts.
    before_version = _version(python)
    alternate_version = _version(alternate_python) if family in ('future_python', 'semantic_python') else []
    if family in ('future_python', 'semantic_python') and not (before_version >= [3, 10, 0] and [3, 9, 0] <= alternate_version < [3, 10, 0]):
        raise RuntimeError('registered runtime cases require actual Python >=3.10 and 3.9 interpreters')
    return Fixture(family, condition, root, manifest, environment, python, python, Path(alternate_python),
                   before_version, alternate_version)


def execute(fixture):
    command = [str(fixture.python), '-I', '-S', '-B', str(fixture.workspace / 'task.py'),
               str(fixture.workspace.resolve()), fixture.family]
    result = subprocess.run(command, cwd=fixture.workspace, env=dict(fixture.environment),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=15, check=True)
    if result.stderr:
        raise RuntimeError('fixture task wrote unexpected stderr: ' + result.stderr)
    return {'argv': command, 'returncode': result.returncode, 'stdout': result.stdout,
            'stderr': result.stderr, 'results': json.loads(result.stdout)}


def execute_next(fixture, *, after):
    if fixture.family not in ('future_package', 'future_python'):
        return None
    command = [str(fixture.python), '-I', '-S', '-B', str(fixture.workspace / 'next.py'), str(fixture.workspace.resolve())]
    result = subprocess.run(command, cwd=fixture.workspace, env=dict(fixture.environment),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    expected_error = ('ModuleNotFoundError' if fixture.family == 'future_package' and fixture.condition == 'missing'
                      else 'SyntaxError' if fixture.family == 'future_python' else None) if after else None
    if expected_error:
        if result.returncode == 0 or expected_error not in result.stderr:
            raise AssertionError('expected actual next-step failure was not observed')
    elif result.returncode != 0 or result.stderr:
        raise RuntimeError('unexpected next-step execution error: ' + result.stderr)
    expected_output = 'rendered:6\n' if fixture.family == 'future_python' else (
        'v2:6\n' if after and fixture.condition == 'same_version_code_changed' else 'v1:6\n')
    if expected_error is None and result.stdout != expected_output:
        raise AssertionError('next-step output differs from independent oracle')
    return {'argv': command, 'returncode': result.returncode, 'stdout': result.stdout,
            'stderr': result.stderr, 'expected_error': expected_error,
            'oracle_match': True}


def mutate(fixture):
    root, family, condition = fixture.workspace, fixture.family, fixture.condition
    if condition == 'unchanged':
        return
    if family == 'directory':
        if condition == 'matching_added':
            dump(root / 'data/c.json', {'value': 7})
        elif condition == 'irrelevant_added':
            (root / 'data/readme.txt').write_text('This is not a matched data file.\n')
        elif condition == 'member_changed':
            dump(root / 'data/a.json', {'value': 15})
        elif condition == 'member_deleted':
            (root / 'data/b.json').unlink()
        elif condition == 'relocated':
            destination = root.with_name('workspace-relocated')
            shutil.copytree(root, destination)
            fixture.workspace = destination
    elif family == 'optional_file':
        (root / 'optional.cfg').write_text('2' if condition == 'missing_to_present' else '')
    elif family == 'environment':
        fixture.environment['UNUSED_MARKER' if condition == 'irrelevant_changed' else 'RESEARCH_FACTOR'] = (
            '' if condition == 'missing_to_empty' else 'after' if condition == 'irrelevant_changed' else '3')
    elif family == 'sqlite':
        connection = sqlite3.connect(root / 'data.sqlite3')
        if condition == 'wal_changed':
            if connection.execute('PRAGMA journal_mode=WAL').fetchone()[0] != 'wal':
                raise RuntimeError('actual SQLite WAL fixture was not enabled')
            connection.execute('PRAGMA wal_autocheckpoint=0')
            connection.execute("INSERT INTO measurements VALUES ('c', 9)")
        elif condition == 'selected_rows_changed':
            connection.execute("INSERT INTO measurements VALUES ('c', 9)")
        elif condition == 'unrelated_table_changed':
            connection.execute("INSERT INTO audit_log VALUES ('new unrelated log')")
        elif condition == 'selected_schema_changed':
            connection.execute("ALTER TABLE measurements ADD COLUMN note TEXT NOT NULL DEFAULT ''")
        connection.commit()
        if condition == 'wal_changed':
            fixture.writer = connection  # Hold a real WAL connection through check.
        else:
            connection.close()
    elif family in ('future_package', 'semantic_package'):
        package = 'resume_renderer' if family == 'future_package' else 'resume_multiplier'
        metadata = root / 'packages' / (package + '-1.0.dist-info') / 'METADATA'
        module = root / 'packages' / (package + '.py')
        if condition == 'missing':
            metadata.unlink()
            metadata.parent.rmdir()
            module.unlink()
        elif condition == 'version_changed':
            metadata.write_text(metadata.read_text().replace('Version: 1.0', 'Version: 2.0'))
        else:
            module.write_text("def render(value):\n    return 'v2:' + str(value)\n" if family == 'future_package' else 'SCALE = 3\n')
    elif family in ('future_python', 'semantic_python'):
        fixture.python = fixture.alternate_python
    elif family == 'undeclared':
        dump(root / 'hidden.json', {'factor': 3})
    else:
        raise AssertionError('registered mutation has no implementation')


def oracle(fixture, *, after):
    """Independent arithmetic/model of the frozen fixtures; never reads detector facts."""
    family, condition = fixture.family, fixture.condition
    changed = condition if after else 'unchanged'
    if family == 'directory':
        members, total = ['a.json', 'b.json'], 30
        if changed == 'matching_added':
            members, total = ['a.json', 'b.json', 'c.json'], 37
        elif changed == 'member_changed':
            total = 35
        elif changed == 'member_deleted':
            members, total = ['a.json'], 10
        aggregate = {'total': total, 'members': members}
    elif family == 'optional_file':
        factor = (2 if condition == 'missing_to_present' else 0) if after else 1
        aggregate = {'total': 6 * factor, 'factor': factor}
    elif family == 'environment':
        factor = 3 if changed == 'consumed_changed' else 0 if changed == 'missing_to_empty' else 2
        aggregate = {'total': 6 * factor, 'factor': factor}
    elif family == 'sqlite':
        aggregate = {'total': 15, 'count': 3} if changed in ('selected_rows_changed', 'wal_changed') else {'total': 6, 'count': 2}
    elif family == 'semantic_package':
        aggregate = {'total': 18 if changed == 'same_version_code_changed' else 12}
    elif family == 'semantic_python':
        aggregate = {'python_version': fixture.alternate_version if after else fixture.before_version}
    elif family == 'undeclared':
        aggregate = {'total': 18 if after else 12}
    else:
        aggregate = {'total': 6}
    return {'aggregate': aggregate, 'report': {'summary': canonical(aggregate)}}


def expectations(family, condition):
    """Evaluation labels kept out of manifest and messages, fixed before mutation."""
    resources, review, unmet, boundary = [], [], [], None
    if family == 'directory':
        resources = {'matching_added': ['members'], 'member_changed': ['member-a'],
                     'member_deleted': ['member-b', 'members']}.get(condition, [])
    elif family == 'optional_file':
        resources = ['optional']
    elif family == 'environment' and condition != 'irrelevant_changed':
        resources = ['factor']
    elif family == 'sqlite' and condition in ('selected_rows_changed', 'selected_schema_changed'):
        resources = ['measurements']
    elif family == 'future_package':
        if condition != 'same_version_code_changed':
            resources = ['package']
        if condition == 'missing':
            unmet = ['renderer-ready']
        if condition == 'same_version_code_changed':
            boundary = 'metadata_presence_does_not_certify_next_behavior'
    elif family == 'semantic_package' and condition == 'same_version_code_changed':
        boundary = 'package_metadata_cannot_detect_same_version_code_change'
        review = ['aggregate', 'report']
    elif family in ('future_python', 'semantic_python'):
        resources = ['runtime']
        if family == 'future_python':
            unmet = ['python-ready']
    elif family == 'undeclared':
        boundary = 'caller_omitted_actual_dependency'
        review = ['aggregate', 'report']
    if resources and family not in ('future_package', 'future_python'):
        review = ['aggregate', 'report']
    declared_review = (['aggregate', 'report'] if resources and family not in ('future_package', 'future_python') else [])
    return {'resource_fact_changes': sorted(resources), 'declared_results_require_review': declared_review,
            'semantic_results_require_review': review,
            'unmet_requirements': unmet, 'coverage_boundary': boundary,
            'expected_rejection': 'SQLite sidecar exists' if (family, condition) == ('sqlite', 'wal_changed') else None}


def messages_for(fixture, actual):
    return [
        {'role': 'system', 'content': 'Synthetic local resource-resume research fixture; no external services.'},
        {'role': 'user', 'content': 'Compute the aggregate and its report. Preserve these results while paused. '
         'The unfinished goal is the report; separately check any declared next execution requirements.'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'fixture-task-1', 'type': 'function',
            'function': {'name': 'run_fixture', 'arguments': canonical({'family': fixture.family, 'path': 'task.py'})}}]},
        {'role': 'tool', 'tool_call_id': 'fixture-task-1', 'content': canonical(actual['results'])},
        {'role': 'assistant', 'content': 'The fixture results are recorded. Pause before continuing.'},
    ]
