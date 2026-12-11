"""Offline mechanism screen, independent numerical oracle, no model API calls.

Fixtures are synthetic development cases, not a held-out research benchmark.
The goal-matched batch comparator intentionally returns the same current values:
it prevents presenting a compact certificate as intrinsically fewer tokens than
an equally compact deterministic batch. Only UTF-8 bytes are counted offline.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from experiments.claim_resume import core
from experiments.concord_migration.transport import canonical

KEY = b'public synthetic fixture key only' * 2
CONDITIONS = ('unchanged', 'irrelevant_json_field', 'scores_change_claim_holds',
              'scores_cross_threshold', 'new_matching_file', 'new_unmatched_file',
              'new_matching_sql_row', 'new_unmatched_sql_row', 'exact_mean_changes',
              'missing_required_field', 'contract_changed', 'malformed_json')


def save(path, value):
    Path(path).write_bytes(canonical(value) + b'\n')


def contract():
    nodes = {
        'raw': {'op': 'observe', 'selector': {'kind': 'file', 'path': 'measurements.json'}},
        'records': {'op': 'json', 'args': ['raw']},
        'scores': {'op': 'column', 'args': ['records'], 'key': 'score'},
        'mean_score': {'op': 'mean', 'args': ['scores']},
        'threshold': {'op': 'constant', 'value': 80},
        'quality_pass': {'op': 'ge', 'args': ['mean_score', 'threshold']},
        'sample_count': {'op': 'count', 'args': ['scores']},
        'minimum_samples': {'op': 'constant', 'value': 12},
        'sample_pass': {'op': 'ge', 'args': ['sample_count', 'minimum_samples']},
        'files': {'op': 'observe', 'selector': {'kind': 'directory_members', 'path': 'pending', 'pattern': '*.csv'}},
        'file_count': {'op': 'count', 'args': ['files']},
        'zero': {'op': 'constant', 'value': 0},
        'no_pending_files': {'op': 'eq', 'args': ['file_count', 'zero']},
        'rows': {'op': 'observe', 'selector': {'kind': 'sqlite_select', 'path': 'jobs.sqlite',
            'table': 'jobs', 'columns': ['id', 'status'], 'where_eq': {'status': 'pending'}}},
        'pending_jobs': {'op': 'count', 'args': ['rows']},
        'no_pending_jobs': {'op': 'eq', 'args': ['pending_jobs', 'zero']},
    }
    return {'schema': core.SCHEMA, 'nodes': nodes,
            'outputs': ['quality_pass', 'sample_pass', 'no_pending_files', 'no_pending_jobs', 'mean_score']}


def prepare(path, condition):
    if condition not in CONDITIONS:
        raise ValueError('unknown development condition')
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    (path / 'pending').mkdir()
    records = [{'trial': i, 'score': 80 + (i % 5), 'split': 'validation'} for i in range(24)]
    save(path / 'measurements.json', records)
    with closing(sqlite3.connect(path / 'jobs.sqlite')) as connection, connection:
        connection.execute('CREATE TABLE jobs (id INTEGER PRIMARY KEY, status TEXT)')
        connection.execute('INSERT INTO jobs VALUES (1, ?)', ('done',))
    definition = contract()
    history = [
        {'role': 'system', 'content': 'Assist with a research report. Treat observations as time-stamped evidence.'},
        {'role': 'user', 'content': 'The validation gate requires mean score >= 80, at least 12 measurements, no pending CSV inputs, and no pending jobs. Keep these requirements when resuming.'},
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'read_previous', 'type': 'function', 'function': {'name': 'read_measurements', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'read_previous', 'content': canonical(records).decode()},
    ]
    checkpoint, capture = core.capture(path, definition, history, key=KEY)
    goals = ['quality_pass', 'sample_pass', 'no_pending_files', 'no_pending_jobs']
    if condition == 'irrelevant_json_field':
        for row in records:
            row['split'] = 'validation-renamed'
        save(path / 'measurements.json', records)
    elif condition in {'scores_change_claim_holds', 'exact_mean_changes'}:
        for row in records:
            row['score'] += 1
        save(path / 'measurements.json', records)
        if condition == 'exact_mean_changes':
            goals = ['mean_score']
    elif condition == 'scores_cross_threshold':
        for row in records:
            row['score'] -= 5
        save(path / 'measurements.json', records)
    elif condition == 'new_matching_file':
        (path / 'pending' / 'new.csv').write_text('score\n92\n')
    elif condition == 'new_unmatched_file':
        (path / 'pending' / 'notes.txt').write_text('New lab note; not an input file.\n')
    elif condition in {'new_matching_sql_row', 'new_unmatched_sql_row'}:
        with closing(sqlite3.connect(path / 'jobs.sqlite')) as connection, connection:
            connection.execute('INSERT INTO jobs VALUES (2, ?)',
                               ('pending' if condition == 'new_matching_sql_row' else 'done',))
    elif condition == 'missing_required_field':
        del records[0]['score']
        save(path / 'measurements.json', records)
    elif condition == 'contract_changed':
        definition['nodes']['threshold']['value'] = 90
    elif condition == 'malformed_json':
        (path / 'measurements.json').write_text('{incomplete')
    return {'workspace': str(path), 'contract': definition, 'history': history,
            'checkpoint': checkpoint, 'goals': goals, 'capture_cost': capture['cost']}


def oracle(path, goals):
    """Independent implementation; never invokes the expression interpreter."""
    path = Path(path)
    scores = [r['score'] for r in json.loads((path / 'measurements.json').read_text())]
    total, n = sum(scores), len(scores)
    from fractions import Fraction
    mean = Fraction(total, n)
    with closing(sqlite3.connect('file:' + str(path / 'jobs.sqlite') + '?mode=ro', uri=True)) as db:
        count = db.execute('SELECT COUNT(*) FROM jobs WHERE status = ?', ('pending',)).fetchone()[0]
    all_values = {'quality_pass': total >= 80 * n, 'sample_pass': n >= 12,
                  'no_pending_files': not any(p.suffix == '.csv' for p in (path / 'pending').iterdir()),
                  'no_pending_jobs': count == 0,
                  'mean_score': mean.numerator if mean.denominator == 1 else {'rational': [mean.numerator, mean.denominator]}}
    return {g: all_values[g] for g in goals}


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    expected_errors = {'missing_required_field': 'KeyError', 'contract_changed': 'ValueError', 'malformed_json': 'JSONDecodeError'}
    protocol = {'schema': 'claim-screen/1', 'conditions': list(CONDITIONS),
                'model_calls': 0, 'offline_unit': 'UTF-8 bytes, NOT model tokens',
                'scope': 'Synthetic development fixtures; manually authored executable contracts; stable local workspace.',
                'strong_baseline': 'One goal-matched deterministic batch with the same output payload.',
                'expected_errors': expected_errors}
    save(output / 'protocol.json', protocol)
    for condition in CONDITIONS:
        fixture = prepare(output / condition / 'workspace', condition)
        save(output / condition / 'fixture.json', fixture)
        before = core.digest(fixture['history'])
        try:
            result = core.resume(fixture['workspace'], fixture['contract'], fixture['history'],
                fixture['checkpoint'], fixture['goals'], key=KEY)
        except Exception as error:
            if condition not in expected_errors or type(error).__name__ != expected_errors[condition]:
                save(output / 'failure.json', {'condition': condition, 'error_type': type(error).__name__, 'error': str(error)})
                raise
            rows.append({'condition': condition, 'status': 'expected_error', 'error_type': type(error).__name__})
            continue
        if condition in expected_errors:
            raise AssertionError('Expected error was incorrectly admitted')
        expected = oracle(fixture['workspace'], fixture['goals'])
        if result['values'] != expected or core.digest(fixture['history']) != before:
            raise AssertionError('Oracle mismatch or original history mutation')
        baseline = core.evaluate(fixture['workspace'], fixture['contract'], fixture['goals'], key=KEY)
        if baseline['values'] != result['values'] or baseline['cost'] != result['cost']:
            raise AssertionError('Goal-matched batch comparator differs')
        payload = canonical({'current': result['values']})
        row = {'condition': condition, 'status': 'correct', 'current': result['values'],
               'changed_sources': len(result['changed_sources']),
               'changed_outputs': result['changed_outputs'],
               'preserved_claims_after_source_change': result['unchanged_despite_source_change'],
               'local_cost': result['cost'], 'elapsed_seconds': result['elapsed_seconds'],
               'goal_batch_payload_bytes': len(payload), 'claim_values_payload_bytes': len(payload),
               'certificate_payload_bytes': len(canonical(result['confirmation'])),
               'history_unchanged': True}
        save(output / condition / 'result.json', result)
        rows.append(row)
    summary = {'protocol': protocol, 'cases': rows,
               'successful_cases': sum(r['status'] == 'correct' for r in rows),
               'expected_errors': sum(r['status'] == 'expected_error' for r in rows),
               'model_calls': 0, 'token_savings_measured': False,
               'claim': 'Selective validation works within the interpreter. It does not beat a goal-matched deterministic batch on payload size or local I/O.'}
    save(output / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.output)
    print(json.dumps({k: summary[k] for k in ('successful_cases', 'expected_errors', 'model_calls', 'token_savings_measured')}, ensure_ascii=False))
