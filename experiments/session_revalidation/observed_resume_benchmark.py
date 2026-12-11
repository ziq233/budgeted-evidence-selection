"""Registered, zero-model mechanism tests for execution-observed resume receipts.

The trusted fixture programs obtain dependencies through the same tools used to
compute their actual historical values. This is opt-in mediation, not a Python
sandbox or tracing of arbitrary I/O. The direct-Path case deliberately bypasses
the tools and remains a recorded coverage miss. All initial production happens
before any mutations; registered pre-pause mutations then precede all pause
snapshots, and recovery mutations follow all frozen checkpoints. The matrix is
synthetic mechanism evidence, not a token-saving or natural-task evaluation.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import copy
import fnmatch
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import stat
import sys
import traceback

from experiments.session_revalidation import observed_resume
from experiments.session_revalidation import resource_adapters


ROOT = Path(__file__).resolve().parents[2]
HMAC_KEY = b'PUBLIC-SYNTHETIC-OBSERVATION-FIXTURE-KEY-20261011'
CASES = (
    ('directory', 'unchanged'),
    ('directory', 'matching_added'),
    ('directory', 'irrelevant_added'),
    ('environment', 'selected_file_changed'),
    ('environment', 'unselected_file_changed'),
    ('environment', 'branch_toggled'),
    ('mediated_module', 'same_version_code_changed'),
    ('bypass_module', 'same_version_code_changed'),
    ('sqlite', 'cited_row_changed'),
    ('sqlite', 'uncited_row_changed'),
    ('sqlite', 'unused_column_changed'),
    ('sqlite', 'empty_result_gets_row'),
    ('sqlite', 'wal_refused'),
    ('history', 'pre_pause_drift'),
    ('history', 'post_pause_drift'),
    ('history', 'aba_return_to_production'),
    ('source', 'behavior_changed'),
    ('source', 'comment_only'),
    ('graph', 'goal_parent_changed'),
    ('graph', 'unselected_branch_changed'),
    ('optional_file', 'prior_absence_becomes_present'),
    ('control', 'unchanged'),
)
CODE_FILES = (
    'experiments/session_revalidation/resource_adapters.py',
    'experiments/session_revalidation/receipt_tools.py',
    'experiments/session_revalidation/observed_resume.py',
    'experiments/session_revalidation/observed_resume_benchmark.py',
    'experiments/session_revalidation/test_observed_resume_benchmark.py',
)
PROGRAM_ORDER = ('aggregate', 'report', 'side')
SELECTED_RESULTS = ['aggregate', 'report']
REPORT_SOURCE = "def produce(ctx):\n    return {'result': ctx.result('aggregate')}\n"
SIDE_SOURCE = "def produce(ctx):\n    return ctx.read_text('data/side.txt')\n"
SIMPLE_SOURCE = "def produce(ctx):\n    return ctx.read_json('data/input.json')['value']\n"
DIRECTORY_SOURCE = """def produce(ctx):
    members = ctx.members('data/batch', '*.json')
    return sum(ctx.read_json('data/batch/' + item['name'])['value']
               for item in members if item['type'] == 'file')
"""
ENVIRONMENT_SOURCE = """def produce(ctx):
    branch = ctx.env('MODE')
    if branch not in ('left', 'right'):
        raise ValueError('MODE must be left or right')
    return ctx.read_json('data/' + branch + '.json')['value']
"""
MEDIATED_MODULE_SOURCE = """def produce(ctx):
    source = ctx.read_text('packages/demo.py')
    module = {}
    exec(compile(source, 'packages/demo.py', 'exec'), module)
    return module['transform'](ctx.read_json('data/input.json')['value'])
"""
OPTIONAL_SOURCE = """def produce(ctx):
    value = ctx.read_text('data/optional.txt')
    return 'absent' if value is None else value.strip()
"""


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: digest(ROOT / name) for name in CODE_FILES}


def tree(workspace):
    """Independent integrity ledger; its full-workspace reads are not detector cost."""
    result = {}
    for path in sorted(Path(workspace).rglob('*')):
        state = path.lstat()
        name = path.relative_to(workspace).as_posix()
        if stat.S_ISLNK(state.st_mode):
            raise ValueError('fixture unexpectedly contains a symbolic link')
        if stat.S_ISREG(state.st_mode):
            result[name] = {'kind': 'file', 'sha256': digest(path), 'bytes': state.st_size,
                            'mtime_ns': state.st_mtime_ns, 'mode': stat.S_IMODE(state.st_mode)}
        elif stat.S_ISDIR(state.st_mode):
            result[name] = {'kind': 'directory', 'mode': stat.S_IMODE(state.st_mode)}
        else:
            raise ValueError('fixture unexpectedly contains a special file')
    return result


def assert_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(label + ': ' + repr(actual) + ' != ' + repr(expected))


def expectations(family, condition):
    if (family, condition) not in CASES:
        raise ValueError('unregistered observed-resume condition')
    output_changes = condition in {
        'matching_added', 'selected_file_changed', 'branch_toggled',
        'same_version_code_changed', 'cited_row_changed', 'empty_result_gets_row',
        'wal_refused', 'pre_pause_drift', 'post_pause_drift', 'behavior_changed',
        'goal_parent_changed', 'prior_absence_becomes_present',
    }
    observed_review = output_changes and family != 'bypass_module'
    observed_review |= condition == 'comment_only'
    refusal = condition == 'wal_refused'
    pause_review = observed_review
    if condition == 'pre_pause_drift':
        pause_review = False
    elif condition == 'aba_return_to_production':
        pause_review = True
    broad_review = observed_review or condition in ('uncited_row_changed', 'unused_column_changed')
    return {
        'actual_selected_results_changed': SELECTED_RESULTS if output_changes else [],
        'actual_all_results_changed': (SELECTED_RESULTS if output_changes else []) +
                                     (['side'] if condition == 'unselected_branch_changed' else []),
        'receipt_contract_results_require_review': None if refusal else (SELECTED_RESULTS if observed_review else []),
        'pause_only_results_require_review': None if refusal else (SELECTED_RESULTS if pause_review else []),
        'whole_table_results_require_review': None if refusal else (SELECTED_RESULTS if broad_review else []),
        'known_coverage_miss': family == 'bypass_module',
        'expected_refusal': 'SQLite sidecar exists' if refusal else None,
        'conservative_review_without_output_change': condition == 'comment_only',
        'pre_pause_mutation': condition in ('pre_pause_drift', 'aba_return_to_production'),
        'recovery_mutation': condition not in ('unchanged', 'pre_pause_drift'),
        'phase_semantics': ('production A; pause B; recovery A' if condition == 'aba_return_to_production'
                            else 'production A; pause B; recovery B' if condition == 'pre_pause_drift'
                            else 'production A; pause A; recovery registered mutation'),
    }


def expected_values(family, condition, *, after):
    """Hand-registered fixture business oracle; no detector or filesystem reads."""
    if family == 'directory':
        aggregate = 6 if after and condition == 'matching_added' else 3
    elif family == 'environment':
        aggregate = 11 if after and condition == 'selected_file_changed' else (
            20 if after and condition == 'branch_toggled' else 10)
    elif family in ('mediated_module', 'bypass_module'):
        aggregate = 12 if after else 8
    elif family == 'sqlite':
        if condition == 'empty_result_gets_row':
            aggregate = ['Gamma'] if after else []
        else:
            aggregate = ['Omega'] if after and condition in ('cited_row_changed', 'wal_refused') else ['Alpha']
    elif family == 'optional_file':
        aggregate = 'present' if after else 'absent'
    else:
        changed = after and condition in ('pre_pause_drift', 'post_pause_drift', 'behavior_changed', 'goal_parent_changed')
        aggregate = 9 if changed else 4
    return {'aggregate': aggregate, 'report': {'result': aggregate},
            'side': 'side changed\n' if after and condition == 'unselected_branch_changed' else 'side unchanged\n'}


def create_fixture(workspace, family, condition):
    workspace = Path(workspace)
    workspace.mkdir(parents=True)
    (workspace / 'programs').mkdir()
    (workspace / 'data').mkdir()
    (workspace / 'data/side.txt').write_text('side unchanged\n', encoding='utf-8')
    dump(workspace / 'data/input.json', {'value': 4})
    environment = {}
    source = SIMPLE_SOURCE
    if family == 'directory':
        (workspace / 'data/batch').mkdir()
        dump(workspace / 'data/batch/a.json', {'value': 1})
        dump(workspace / 'data/batch/b.json', {'value': 2})
        source = DIRECTORY_SOURCE
    elif family == 'environment':
        environment['MODE'] = 'left'
        dump(workspace / 'data/left.json', {'value': 10})
        dump(workspace / 'data/right.json', {'value': 20})
        source = ENVIRONMENT_SOURCE
    elif family in ('mediated_module', 'bypass_module'):
        metadata = workspace / 'packages/demo-1.0.dist-info'
        metadata.mkdir(parents=True)
        (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n', encoding='utf-8')
        (workspace / 'packages/demo.py').write_text('def transform(value):\n    return value * 2\n', encoding='utf-8')
        source = MEDIATED_MODULE_SOURCE
        if family == 'bypass_module':
            # The absolute literal is in the observed program, but this direct
            # Path read is deliberately outside ctx and has no receipt.
            source = "from pathlib import Path\n\ndef produce(ctx):\n    source = Path(" + repr(str(workspace / 'packages/demo.py')) + ").read_text(encoding='utf-8')\n    module = {}\n    exec(compile(source, 'packages/demo.py', 'exec'), module)\n    return module['transform'](ctx.read_json('data/input.json')['value'])\n"
    elif family == 'sqlite':
        with closing(sqlite3.connect(workspace / 'sources.db')) as connection, connection:
            connection.execute('CREATE TABLE papers (id TEXT PRIMARY KEY, title TEXT, cited INTEGER, notes TEXT)')
            connection.executemany('INSERT INTO papers VALUES (?, ?, ?, ?)', [
                ('p1', 'Alpha', 1, 'first note'), ('p2', 'Beta', 0, 'second note')])
        citation_flag = 2 if condition == 'empty_result_gets_row' else 1
        source = "def produce(ctx):\n    rows = ctx.select_rows('sources.db', 'papers', ['id', 'title'], {'cited': " + str(citation_flag) + "})\n    return sorted(row['title'] for row in rows)\n"
    elif family == 'optional_file':
        source = OPTIONAL_SOURCE
    for name, body in (('aggregate', source), ('report', REPORT_SOURCE), ('side', SIDE_SOURCE)):
        (workspace / ('programs/' + name + '.py')).write_text(body, encoding='utf-8')
    return {'id': family + '__' + condition, 'family': family, 'condition': condition,
            'workspace': workspace, 'environment': environment, 'wal_connection': None}


def mutate(fixture, phase):
    """Apply only the registered phase mutation in this isolated new fixture."""
    workspace = fixture['workspace']
    family, condition = fixture['family'], fixture['condition']
    if phase == 'pre_pause':
        if condition in ('pre_pause_drift', 'aba_return_to_production'):
            dump(workspace / 'data/input.json', {'value': 9})
        return
    if phase != 'recovery':
        raise ValueError('unknown mutation phase')
    if condition in ('unchanged', 'pre_pause_drift'):
        return
    if family == 'directory':
        if condition == 'matching_added':
            dump(workspace / 'data/batch/c.json', {'value': 3})
        elif condition == 'irrelevant_added':
            (workspace / 'data/batch/notes.txt').write_text('not a JSON batch input\n', encoding='utf-8')
        else:
            raise ValueError('unknown directory mutation')
    elif family == 'environment':
        if condition == 'branch_toggled':
            fixture['environment']['MODE'] = 'right'
        else:
            branch = 'left' if condition == 'selected_file_changed' else 'right'
            dump(workspace / ('data/' + branch + '.json'), {'value': 11 if branch == 'left' else 99})
    elif family in ('mediated_module', 'bypass_module'):
        (workspace / 'packages/demo.py').write_text('def transform(value):\n    return value * 3\n', encoding='utf-8')
    elif family == 'sqlite':
        if condition == 'wal_refused':
            connection = sqlite3.connect(workspace / 'sources.db')
            fixture['wal_connection'] = connection
            assert_equal(connection.execute('PRAGMA journal_mode=WAL').fetchone()[0], 'wal', 'WAL setup')
            connection.execute('PRAGMA wal_autocheckpoint=0')
            connection.execute("UPDATE papers SET title='Omega' WHERE id='p1'")
            connection.commit()
            if not (workspace / 'sources.db-wal').is_file():
                raise AssertionError('registered WAL sidecar was not created')
        else:
            with closing(sqlite3.connect(workspace / 'sources.db')) as connection, connection:
                if condition == 'cited_row_changed':
                    connection.execute("UPDATE papers SET title='Omega' WHERE id='p1'")
                elif condition == 'uncited_row_changed':
                    connection.execute("UPDATE papers SET title='Uncited replacement' WHERE id='p2'")
                elif condition == 'unused_column_changed':
                    connection.execute("UPDATE papers SET notes='unused note changed' WHERE id='p1'")
                elif condition == 'empty_result_gets_row':
                    connection.execute("INSERT INTO papers VALUES ('p3', 'Gamma', 2, 'third note')")
                else:
                    raise ValueError('unknown SQLite mutation')
    elif family == 'history':
        dump(workspace / 'data/input.json', {'value': 4 if condition == 'aba_return_to_production' else 9})
    elif family == 'source':
        body = "def produce(ctx):\n    return ctx.read_json('data/input.json')['value'] + 5\n" if condition == 'behavior_changed' else SIMPLE_SOURCE + '\n# A comment with no effect on the produced JSON value.\n'
        (workspace / 'programs/aggregate.py').write_text(body, encoding='utf-8')
    elif family == 'graph':
        if condition == 'goal_parent_changed':
            dump(workspace / 'data/input.json', {'value': 9})
        else:
            (workspace / 'data/side.txt').write_text('side changed\n', encoding='utf-8')
    elif family == 'optional_file':
        (workspace / 'data/optional.txt').write_text('present\n', encoding='utf-8')
    else:
        raise ValueError('unregistered fixture mutation')


class _ReplayContext:
    """Independent native I/O for executing actual fixture programs after drift.

    This is evaluator code, never the detector or a fallback path. It intentionally
    supports ordinary SQLite WAL reads so an expected detector refusal still has
    a measurable business-output oracle. All data and code are synthetic/trusted.
    """
    def __init__(self, workspace, environment, values):
        self.workspace, self.environment, self.values = workspace, environment, values

    def read_text(self, path):
        try:
            return (self.workspace / path).read_text(encoding='utf-8')
        except FileNotFoundError:
            return None

    def read_json(self, path):
        return json.loads(self.read_text(path))

    def env(self, name):
        try:
            return self.environment[name]
        except KeyError:
            return None

    def members(self, path, pattern):
        return sorted([{'name': item.name, 'type': 'directory' if item.is_dir() else 'file'}
                       for item in (self.workspace / path).iterdir()
                       if fnmatch.fnmatchcase(item.name, pattern)], key=lambda item: item['name'])

    def select_rows(self, path, table, columns, where_eq):
        statement = 'SELECT ' + ','.join('"' + name + '"' for name in columns) + ' FROM "' + table + '"'
        keys = sorted(where_eq)
        if keys:
            statement += ' WHERE ' + ' AND '.join('"' + name + '" IS ?' for name in keys)
        with closing(sqlite3.connect((self.workspace / path).as_uri() + '?mode=ro', uri=True)) as connection:
            connection.execute('PRAGMA query_only=ON')
            return [dict(zip(columns, row)) for row in connection.execute(statement, tuple(where_eq[name] for name in keys))]

    def result(self, identifier):
        return copy.deepcopy(self.values[identifier])


def replay(fixture):
    values = {}
    context = _ReplayContext(fixture['workspace'], fixture['environment'], values)
    for name in PROGRAM_ORDER:
        path = fixture['workspace'] / ('programs/' + name + '.py')
        namespace = {'__file__': str(path), '__name__': '__fixture_replay__'}
        exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), namespace)
        values[name] = namespace['produce'](context)
    # Validate the business output contract independently of recorder serialization.
    json.dumps(values, allow_nan=False)
    return values


def _table_snapshot(workspace):
    return resource_adapters.snapshot(workspace,
        [{'id': 'whole_papers', 'kind': 'sqlite_table', 'path': 'sources.db', 'table': 'papers'}],
        python=sys.executable, environment={}, package_roots=[], hmac_key=HMAC_KEY)


def _affected(checkpoint, changed_ids):
    """Independent baseline graph propagation, scoped to the frozen goal closure."""
    changed = set(changed_ids)
    selected = set(checkpoint['scope']['selected_results'])
    affected = {step['id'] for step in checkpoint['steps'] if step['id'] in selected and
                changed.intersection(step['observations'])}
    while True:
        expanded = affected | {step['id'] for step in checkpoint['steps'] if step['id'] in selected and
                               affected.intersection(step['parents'])}
        if expanded == affected:
            return sorted(affected)
        affected = expanded


def baselines(checkpoint, bundle, table_before, table_current):
    selected = set(checkpoint['scope']['selected_observations'])
    observations = [item for item in checkpoint['observations'] if item['id'] in selected]
    pause_changed = [item['id'] for item in observations
                     if checkpoint['pause_facts'][item['id']] != bundle['facts'][item['id']]]
    production_changed = []
    for item in observations:
        different = item['fact'] != bundle['facts'][item['id']]
        if item['selector']['kind'] == 'sqlite_select':
            different = table_before['facts'] != table_current['facts']
        if different:
            production_changed.append(item['id'])
    return {
        'pause_only': {'changed_observations': pause_changed,
                       'results_require_review': _affected(checkpoint, pause_changed),
                       'comparison': 'Same selected receipts and current facts, using pause facts instead of production facts; mechanism counterfactual, not an additional detector run.'},
        'whole_table': {'changed_observations': production_changed,
                        'results_require_review': _affected(checkpoint, production_changed),
                        'production_snapshot': table_before, 'current_snapshot': table_current,
                        'comparison': 'Production comparison with SQLite projected receipts replaced by a full ordinary-table snapshot; other selectors and graph identical, local costs differ.'},
    }


def _score(predicted, expected):
    p, e = set(predicted), set(expected)
    return {'true_positive': len(p & e), 'false_positive': len(p - e),
            'false_negative': len(e - p), 'true_negative': len(set(SELECTED_RESULTS) - p - e)}


def summarize(records, protocol):
    accepted = [row for row in records if row['status'] != 'expected_refusal']
    comparison = {}
    for method in ('observed_production', 'pause_only', 'whole_table'):
        scores = [_score(row['predictions'][method], row['actual_selected_results_changed']) for row in accepted]
        comparison[method] = {key: sum(score[key] for score in scores)
                              for key in ('true_positive', 'false_positive', 'false_negative', 'true_negative')}
        comparison[method].update(accepted_cases=len(accepted), scoped_result_decisions=2 * len(accepted))
    costs = {}
    for stage in ('record', 'pause', 'check'):
        rows = [row[stage + '_cost'] for row in records if row[stage + '_cost'] is not None]
        counters = sorted({key for cost in rows for key, value in cost.items()
                           if type(value) in (int, float) and key != 'elapsed_seconds'})
        costs[stage] = {key: sum(row.get(key, 0) for row in rows) for key in counters}
        costs[stage]['completed_cost_records'] = len(rows)
        if any('elapsed_seconds' in row for row in rows):
            costs[stage]['measured_elapsed_seconds'] = sum(row.get('elapsed_seconds', 0) for row in rows)
    return {
        'schema': 'observed-resume-benchmark-summary/1',
        'registered_cases': len(protocol['cases']), 'completed_cases': len(records),
        'accepted_checks': len(accepted),
        'receipt_contract_matches': sum(row['receipt_contract_match'] for row in accepted),
        'business_oracle_matches': sum(row['business_oracle_match'] for row in records),
        'expected_refusals': [row['id'] for row in records if row['status'] == 'expected_refusal'],
        'known_coverage_misses': [row['id'] for row in accepted if row['status'] == 'known_coverage_miss'],
        'conservative_review_without_output_change': [row['id'] for row in accepted
            if row['predictions']['observed_production'] and not row['actual_selected_results_changed']],
        'read_only_pauses': sum(row['read_only_pause'] for row in records),
        'read_only_checks': sum(row['read_only_check'] for row in records),
        'comparison_vs_actual_selected_business_output_difference': comparison,
        'cost': costs, 'model_calls': 0, 'provider_tokens': None, 'token_savings_measured': False,
        'limitations': [
            '22 registered synthetic mechanism conditions, not 22 independently sampled natural tasks.',
            'Historical dependency receipts are automatically recorded only for calls through ctx; direct Python I/O is outside coverage.',
            'Historical production, pause, and recovery are distinct states; this net-state comparison is not a complete transition log.',
            'Equivalent selector values do not establish correctness of unobserved inputs, hidden state, or arbitrary external effects.',
            'A changed exact program source is conservative; a comment alone need not change the business output.',
            'The SQL selector covers projected rows satisfying bounded equality predicates, not general SQL or arbitrary database environments.',
            'WAL is explicitly rejected, not recovered; its partial failed-check cost is unavailable, not zero.',
            'Integrity ledgers, native business replay, baselines, and artifact writes are outside detector cost.',
            'No API continuation or token estimate was performed; local selectivity does not itself establish token savings.',
        ],
    }


def run(output, *, cases=CASES):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('output already exists; overwrite and retry are prohibited: ' + str(output))
    cases = tuple(cases)
    if not cases or len(set(cases)) != len(cases) or any(case not in CASES for case in cases):
        raise ValueError('cases must be a unique nonempty registered subset')
    output.mkdir(parents=True)
    frozen_code = code_hashes()
    protocol = {
        'schema': 'observed-resume-benchmark/1',
        'cases': [{'id': family + '__' + condition, 'family': family, 'condition': condition,
                   'expectations': expectations(family, condition),
                   'before_oracle': expected_values(family, condition, after=False),
                   'after_oracle': expected_values(family, condition, after=True)} for family, condition in cases],
        'execution_order': [family + '__' + condition for family, condition in cases],
        'code_sha256': frozen_code, 'api_calls_planned': 0,
        'goals': ['report'], 'program_order': list(PROGRAM_ORDER),
        'dependency_provenance': 'Actual calls through receipt tools during production; program source and ctx.result edges are recorded automatically. No manual input manifest.',
        'historical_model_context': 'Constructed actual recorder outputs, complete same prefix supplied at resume; no live model.',
        'phases': ['register protocol and labels', 'execute and persist all initial productions',
                   'apply registered pre-pause mutations', 'persist all checkpoints and historical messages',
                   'apply registered recovery mutations', 'read-only check', 'native business replay and independent constant oracle'],
        'synthetic_hmac_key': 'Public constant for reproducibility only; not a production secret or authentication guarantee.',
        'failure_rule': 'Persist an unexpected error and stop the complete run; no retry, alternate checker, or degradation.',
        'baselines': ['same-scope pause-fact comparison', 'production facts with SQL projection replaced by whole-table facts'],
        'claim_boundary': 'Selective stale-result evidence under mediated tools, not complete environment coverage or measured token reduction.',
    }
    dump(output / 'protocol.json', protocol)
    fixtures, prepared, productions, records = [], {}, {}, []
    active_case, phase = None, 'initial_production'
    try:
        # All actual historical production is complete before the first mutation.
        for family, condition in cases:
            active_case = family + '__' + condition
            case_dir = output / 'cases' / active_case
            fixture = create_fixture(case_dir / 'workspace', family, condition)
            fixtures.append(fixture)
            recorder = observed_resume.Recorder(fixture['workspace'], environment=fixture['environment'], hmac_key=HMAC_KEY)
            fixture['recorder'] = recorder
            before = tree(fixture['workspace'])
            values = {name: recorder.run(name, 'programs/' + name + '.py') for name in PROGRAM_ORDER}
            after = tree(fixture['workspace'])
            assert_equal(before, after, active_case + ' historical execution mutated workspace')
            assert_equal(values, expected_values(family, condition, after=False), active_case + ' historical business oracle')
            dump(fixture['workspace'] / 'cached_results.json', values)
            dump(case_dir / 'task_before.json', {'values': values, 'execution': 'actual Recorder.run fixture programs'})
            dump(case_dir / 'production_messages.json', recorder.messages)
            dump(case_dir / 'production_environment.json', fixture['environment'])
            dump(case_dir / 'production_tree.json', tree(fixture['workspace']))
            dump(case_dir / 'expectations.json', expectations(family, condition))
            table_before = _table_snapshot(fixture['workspace']) if family == 'sqlite' else None
            dump(case_dir / 'whole_table_production.json', table_before)
            fixture['table_before'] = table_before
            productions[active_case] = {name: digest(case_dir / (name + '.json')) for name in
                                       ('task_before', 'production_messages', 'production_environment',
                                        'production_tree', 'expectations', 'whole_table_production')}
        assert_equal(code_hashes(), frozen_code, 'code changed during initial production')
        dump(output / 'production_frozen.json', {'cases': productions,
             'all_initial_production_before_any_mutation': True, 'code_sha256': frozen_code})
        phase = 'registered_pre_pause_mutations'
        for fixture in fixtures:
            active_case = fixture['id']
            mutate(fixture, 'pre_pause')
        phase = 'pause'
        for fixture in fixtures:
            active_case = fixture['id']
            case_dir = output / 'cases' / active_case
            for name, expected in productions[active_case].items():
                assert_equal(digest(case_dir / (name + '.json')), expected, active_case + ' production artifact changed: ' + name)
            before = tree(fixture['workspace'])
            checkpoint = fixture['recorder'].pause(['report'])
            after = tree(fixture['workspace'])
            assert_equal(before, after, active_case + ' pause mutated workspace')
            messages = fixture['recorder'].messages
            dump(case_dir / 'checkpoint.json', checkpoint)
            dump(case_dir / 'messages.json', messages)
            dump(case_dir / 'pause_environment.json', fixture['environment'])
            dump(case_dir / 'pause_read_only.json', {'before': before, 'after': after, 'unchanged': True})
            prepared[active_case] = {name: digest(case_dir / (name + '.json')) for name in
                                     ('checkpoint', 'messages', 'pause_environment', 'expectations', 'task_before')}
        assert_equal(code_hashes(), frozen_code, 'code changed during pause preparation')
        dump(output / 'prepared.json', {'cases': prepared, 'all_pauses_before_recovery_mutations': True,
             'pre_pause_mutations_are_registered_and_not_claimed_postpause': True, 'code_sha256': frozen_code})
        phase = 'recovery_and_check'
        for fixture in fixtures:
            active_case = fixture['id']
            case_dir = output / 'cases' / active_case
            for name, expected in prepared[active_case].items():
                assert_equal(digest(case_dir / (name + '.json')), expected, active_case + ' pause artifact changed: ' + name)
            checkpoint = json.loads((case_dir / 'checkpoint.json').read_text())
            messages = json.loads((case_dir / 'messages.json').read_text())
            expected = expectations(fixture['family'], fixture['condition'])
            old = json.loads((case_dir / 'task_before.json').read_text())['values']
            mutate(fixture, 'recovery')
            dump(case_dir / 'recovery_environment.json', fixture['environment'])
            before = tree(fixture['workspace'])
            bundle, refusal = None, None
            try:
                bundle = observed_resume.check(fixture['workspace'], checkpoint, messages,
                           environment=fixture['environment'], hmac_key=HMAC_KEY)
            except resource_adapters.ResourceError as error:
                if expected['expected_refusal'] is None or expected['expected_refusal'] not in str(error):
                    raise
                refusal = {'type': type(error).__name__, 'message': str(error),
                           'expected': True, 'stage': 'check', 'completed_cost_record': None,
                           'partial_failure_cost_available': False, 'not_recovery_success': True}
            after = tree(fixture['workspace'])
            assert_equal(before, after, active_case + ' check mutated workspace')
            dump(case_dir / 'check_read_only.json', {'before': before, 'after': after, 'unchanged': True})
            refusal_snapshot = None
            if refusal is not None:
                # Preserve the exact checked WAL/SHM state before independent
                # business replay: even a read-only SQLite reader may change
                # SHM bookkeeping, which is outside the detector execution.
                dump(case_dir / 'rejection.json', refusal)
                refusal_snapshot = case_dir / 'check_workspace_snapshot'
                shutil.copytree(fixture['workspace'], refusal_snapshot, copy_function=shutil.copy2)
                assert_equal(tree(refusal_snapshot), after, active_case + ' preserved refusal state differs')
            # Replay is a separate evaluator and runs only after the detector.
            current = replay(fixture)
            assert_equal(current, expected_values(fixture['family'], fixture['condition'], after=True), active_case + ' recovery business oracle')
            assert_equal(json.loads((fixture['workspace'] / 'cached_results.json').read_text()), old, active_case + ' cached historical values changed')
            actual_all = sorted(name for name in old if old[name] != current[name])
            actual_selected = sorted(set(actual_all) & set(SELECTED_RESULTS))
            assert_equal(actual_all, sorted(expected['actual_all_results_changed']), active_case + ' actual all-result changes')
            assert_equal(actual_selected, expected['actual_selected_results_changed'], active_case + ' actual selected-result changes')
            dump(case_dir / 'task_after.json', {'values': current, 'execution': 'actual fixture source with independent native-I/O replay context; outside detector cost',
                 'independent_registered_oracle': expected_values(fixture['family'], fixture['condition'], after=True)})
            record = {
                'id': active_case, 'family': fixture['family'], 'condition': fixture['condition'],
                'expectations': expected, 'business_oracle_match': True,
                'actual_all_results_changed': actual_all, 'actual_selected_results_changed': actual_selected,
                'read_only_pause': True, 'read_only_check': True, 'cached_results_preserved': True,
                'record_cost': checkpoint['record_cost'], 'pause_cost': checkpoint['pause_cost'],
                'check_cost': None, 'model_calls': 0,
                'workspace_at_check': str(fixture['workspace']),
            }
            if refusal is not None:
                record.update(status='expected_refusal', receipt_contract_match=None,
                              predictions={}, refusal=refusal, preserved_check_workspace=str(refusal_snapshot))
            else:
                if expected['expected_refusal'] is not None:
                    raise AssertionError(active_case + ' expected refusal did not occur')
                assert_equal(sorted(bundle['scope']['selected_results']), SELECTED_RESULTS, active_case + ' goal closure')
                assert_equal(sorted(bundle['affected_results']), expected['receipt_contract_results_require_review'], active_case + ' observed contract')
                assert_equal(sorted(bundle['goal_results_require_review']), ['report'] if expected['receipt_contract_results_require_review'] else [], active_case + ' goal review')
                assert_equal(bundle['model_calls'], 0, active_case + ' model call contract')
                table_current = _table_snapshot(fixture['workspace']) if fixture['family'] == 'sqlite' else None
                comparison = baselines(checkpoint, bundle, fixture['table_before'], table_current)
                assert_equal(comparison['pause_only']['results_require_review'], expected['pause_only_results_require_review'], active_case + ' pause-only baseline')
                assert_equal(comparison['whole_table']['results_require_review'], expected['whole_table_results_require_review'], active_case + ' whole-table baseline')
                dump(case_dir / 'bundle.json', bundle)
                (case_dir / 'notice.txt').write_text(observed_resume.render(bundle), encoding='utf-8')
                dump(case_dir / 'baselines.json', comparison)
                record.update(status='known_coverage_miss' if expected['known_coverage_miss'] else 'accepted',
                    receipt_contract_match=True, check_cost=bundle['cost'],
                    changed_since_production=bundle['changed_since_production'],
                    changed_since_pause=bundle['changed_since_pause'],
                    selected_observations=bundle['scope']['selected_observations'],
                    reusable_result_ids=bundle['reusable_result_ids'],
                    predictions={'observed_production': sorted(bundle['affected_results']),
                                 'pause_only': comparison['pause_only']['results_require_review'],
                                 'whole_table': comparison['whole_table']['results_require_review']})
            records.append(record)
            dump(case_dir / 'result.json', record)
        assert_equal(code_hashes(), frozen_code, 'implementation changed during formal matrix')
        # The final checks cover historical artifacts after all case execution.
        for identifier, hashes in prepared.items():
            for name, expected in hashes.items():
                assert_equal(digest(output / 'cases' / identifier / (name + '.json')), expected,
                             identifier + ' frozen artifact changed at completion: ' + name)
        summary = summarize(records, protocol)
        dump(output / 'results.json', records)
        dump(output / 'summary.json', summary)
        dump(output / 'completion.json', {'complete': True, 'registered_cases': len(cases),
             'code_sha256': frozen_code, 'all_prepared_artifacts_preserved': True,
             'model_calls': 0, 'provider_tokens': None})
        return summary
    except Exception as error:
        dump(output / 'failure.json', {'case': active_case, 'phase': phase,
             'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc(),
             'completed_cases': len(records), 'retry_permitted': False, 'degradation_permitted': False})
        raise
    finally:
        for fixture in fixtures:
            if fixture['wal_connection'] is not None:
                fixture['wal_connection'].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
