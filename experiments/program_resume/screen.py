"""Synthetic development screen; independent oracles, no model/API calls.

Programs (rather than manually authored dependency DAGs) define the tasks. This
does not establish general Python coverage, automatic goal inference, or tokens
saved beyond a strong deterministic batch returning identical current values.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

from experiments.program_resume import runtime
from experiments.concord_migration.transport import canonical

KEY = b'public synthetic program screen key' * 2
ROOT = Path(__file__).resolve().parents[2]
RESEARCH = '''def produce(ctx):
    config = ctx.read_json("config.json")
    selected = config["primary"] if config["mode"] == "primary" else config["secondary"]
    rows = ctx.read_json(selected)
    scores = [row["score"] for row in rows]
    mean = sum(scores) / len(scores)
    pending = ctx.members("pending", "*.csv")
    jobs = ctx.select_rows("jobs.sqlite", "jobs", ["id", "status"], {"status": "pending"})
    return {"quality_pass": mean >= config["threshold"], "sample_pass": len(scores) >= 12,
            "no_pending_files": len(pending) == 0, "no_pending_jobs": len(jobs) == 0,
            "mean_score": mean}
'''
BATCHES = '''def produce(ctx):
    entries = ctx.members("batches", "*.json")
    scores = [ctx.read_json("batches/" + entry["name"])["score"] for entry in entries if entry["type"] == "file"]
    return {"total": sum(scores), "count": len(scores), "enough": sum(scores) >= 100}
'''
JOBS = '''def produce(ctx):
    config = ctx.read_json("config.json")
    rows = ctx.select_rows("jobs.sqlite", "jobs", ["id", "status"], {"status": config["status"]})
    return {"count": len(rows), "none": len(rows) == 0}
'''
CASES = [
    ('research', 'unchanged'), ('research', 'irrelevant_metadata'),
    ('research', 'scores_hold'), ('research', 'scores_cross'),
    ('research', 'branch_switch'), ('research', 'threshold_change'),
    ('research', 'new_csv'), ('research', 'exact_mean'),
    ('research', 'goal_slice'), ('research', 'inactive_data_invalid'),
    ('research', 'missing_field'), ('research', 'malformed_json'),
    ('research', 'source_change'), ('research', 'new_dependency_missing'),
    ('batches', 'unchanged'), ('batches', 'new_matching_member'),
    ('batches', 'new_unmatched_member'), ('batches', 'member_content_change'),
    ('batches', 'empty_then_new_member'),
    ('jobs', 'unchanged'), ('jobs', 'new_matching_row'),
    ('jobs', 'new_unmatched_row'), ('jobs', 'predicate_switch'),
]
ERRORS = {'missing_field': 'KeyError', 'malformed_json': 'JSONDecodeError',
          'source_change': 'ValueError', 'new_dependency_missing': 'ValueError'}
SOURCES = ('experiments/program_resume/__init__.py', 'experiments/program_resume/runtime.py',
           'experiments/program_resume/screen.py', 'experiments/program_resume/test_runtime.py',
           'experiments/program_resume/audit.py', 'agentip/model.py', 'agentip/config.py',
           'experiments/claim_resume/core.py', 'experiments/concord_migration/transport.py',
           'experiments/session_revalidation/observed_resume.py',
           'experiments/session_revalidation/receipt_tools.py',
           'experiments/session_revalidation/resource_adapters.py')


def save(path, value):
    Path(path).write_bytes(canonical(value) + b'\n')


def setup(root, family, condition):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    source = {'research': RESEARCH, 'batches': BATCHES, 'jobs': JOBS}[family]
    (root / 'analysis.py').write_text(source)
    save(root / 'config.json', {'primary': 'primary.json', 'secondary': 'secondary.json',
                              'mode': 'primary', 'threshold': 80, 'status': 'pending'})
    save(root / 'primary.json', [{'score': 80 + i % 5, 'note': 'validation'} for i in range(24)])
    save(root / 'secondary.json', [{'score': 60, 'note': 'validation'} for _ in range(24)])
    (root / 'pending').mkdir()
    (root / 'batches').mkdir()
    if condition != 'empty_then_new_member':
        save(root / 'batches' / 'one.json', {'score': 70})
    with closing(sqlite3.connect(root / 'jobs.sqlite')) as db, db:
        db.execute('CREATE TABLE jobs (id INTEGER PRIMARY KEY, status TEXT)')
        db.execute('INSERT INTO jobs VALUES (1, ?)', ('done',))
    return [{'role': 'system', 'content': 'Resume the same analysis with current evidence.'},
            {'role': 'user', 'content': 'Keep the task requirements. Use the named outputs of analysis.py.'}]


def mutate(root, condition):
    root = Path(root)
    config = json.loads((root / 'config.json').read_text())
    records = json.loads((root / 'primary.json').read_text())
    if condition in {'branch_switch', 'new_dependency_missing'}:
        config['mode'] = 'secondary'
        if condition == 'new_dependency_missing':
            config['secondary'] = 'not_created.json'
        save(root / 'config.json', config)
    elif condition == 'threshold_change':
        config['threshold'] = 90
        save(root / 'config.json', config)
    elif condition == 'predicate_switch':
        config['status'] = 'done'
        save(root / 'config.json', config)
    elif condition in {'irrelevant_metadata', 'scores_hold', 'scores_cross', 'exact_mean', 'missing_field'}:
        for record in records:
            if condition == 'irrelevant_metadata':
                record['note'] = 'renamed'
            elif condition != 'missing_field':
                record['score'] += -10 if condition == 'scores_cross' else 1
        if condition == 'missing_field':
            del records[0]['score']
        save(root / 'primary.json', records)
    elif condition in {'goal_slice', 'malformed_json'}:
        (root / ('jobs.sqlite' if condition == 'goal_slice' else 'primary.json')).write_text('deliberately invalid')
    elif condition == 'inactive_data_invalid':
        (root / 'secondary.json').write_text('{invalid')
    elif condition == 'source_change':
        (root / 'analysis.py').write_text(RESEARCH.replace('>= 12', '>= 30'))
    elif condition == 'new_csv':
        (root / 'pending' / 'new.csv').write_text('score\n90\n')
    elif condition in {'new_matching_member', 'empty_then_new_member'}:
        save(root / 'batches' / 'two.json', {'score': 40})
    elif condition == 'new_unmatched_member':
        (root / 'batches' / 'note.txt').write_text('Not a selected input.')
    elif condition == 'member_content_change':
        save(root / 'batches' / 'one.json', {'score': 110})
    elif condition in {'new_matching_row', 'new_unmatched_row'}:
        with closing(sqlite3.connect(root / 'jobs.sqlite')) as db, db:
            db.execute('INSERT INTO jobs VALUES (2, ?)', ('pending' if condition == 'new_matching_row' else 'done',))
    elif condition != 'unchanged':
        raise ValueError('unknown condition')


def oracle(root, family, goals):
    """Independent reference computation; no compiler, plan, or traced executor."""
    root = Path(root)
    if family == 'research':
        config = json.loads((root / 'config.json').read_text())
        path = config['primary'] if config['mode'] == 'primary' else config['secondary']
        scores = [row['score'] for row in json.loads((root / path).read_text())]
        mean = Fraction(sum(scores), len(scores))
        values = {'quality_pass': mean >= config['threshold'], 'sample_pass': len(scores) >= 12,
                  'mean_score': mean.numerator if mean.denominator == 1 else {'rational': [mean.numerator, mean.denominator]}}
        if 'no_pending_files' in goals:
            values['no_pending_files'] = not any(root.joinpath('pending').glob('*.csv'))
        if 'no_pending_jobs' in goals:
            with closing(sqlite3.connect((root / 'jobs.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
                values['no_pending_jobs'] = db.execute('SELECT COUNT(*) FROM jobs WHERE status = ?', ('pending',)).fetchone()[0] == 0
    elif family == 'batches':
        scores = [json.loads(path.read_text())['score'] for path in sorted((root / 'batches').glob('*.json')) if path.is_file()]
        values = {'total': sum(scores), 'count': len(scores), 'enough': sum(scores) >= 100}
    else:
        status = json.loads((root / 'config.json').read_text())['status']
        with closing(sqlite3.connect((root / 'jobs.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
            count = db.execute('SELECT COUNT(*) FROM jobs WHERE status = ?', (status,)).fetchone()[0]
        values = {'count': count, 'none': count == 0}
    return {g: values[g] for g in goals}


def selectors(result, field):
    return [result['facts'][identity]['selector'] for identity in result[field]]


def run(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    code = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}
    save(output / 'protocol.json', {'schema': 'program-screen/1', 'cases': CASES, 'expected_errors': ERRORS,
         'model_calls': 0, 'token_measurement': None, 'code_sha256': code,
         'scope': 'Synthetic development programs in a restricted language; not natural histories or held-out tasks.',
         'baseline': 'Independent goal-matched deterministic batch returning the same values; compare bytes, not tokens.',
         'failure_policy': 'Expected negative tests are separate cases. Any unexpected error aborts the run.'})
    for name in SOURCES:
        target = output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    rows = []
    for family, condition in CASES:
        case = output / f'{family}__{condition}'
        workspace = case / 'after'
        history = setup(workspace, family, condition)
        checkpoint, capture = runtime.capture(workspace, 'analysis.py', history, key=KEY)
        shutil.copytree(workspace, case / 'before')
        save(case / 'compiled_plan.json', runtime.compile_program((workspace / 'analysis.py').read_text()))
        goals = list(checkpoint['body']['declared_outputs'])
        if family == 'research':
            goals = ['mean_score'] if condition == 'exact_mean' else (['quality_pass'] if condition == 'goal_slice' else goals[:-1])
        save(case / 'capture.json', capture)
        save(case / 'fixture.json', {'history': history, 'checkpoint': checkpoint, 'goals': goals})
        original_history = canonical(history)
        mutate(workspace, condition)
        row = {'family': family, 'condition': condition, 'capture_cost': capture['cost']}
        try:
            result = runtime.resume(workspace, history, checkpoint, goals, key=KEY)
        except Exception as error:
            if type(error).__name__ != ERRORS.get(condition):
                raise
            row.update(status='expected_error', error_type=type(error).__name__, message=str(error),
                       resume_cost=error.resume_cost, expression_steps=error.resume_steps)
            save(case / 'error.json', row)
        else:
            if condition in ERRORS:
                raise AssertionError('expected failure did not occur')
            expected = oracle(workspace, family, goals)
            if result['values'] != expected:
                raise AssertionError('independent oracle mismatch')
            save(case / 'result.json', result)
            save(case / 'oracle.json', expected)
            row.update(status='correct', changed_outputs=result['changed_outputs'],
                       added_dependencies=selectors(result, 'added_dependencies'),
                       resume_cost=result['cost'], expression_steps=result['expression_steps'],
                       current_payload_bytes=len(canonical(result['values'])),
                       strong_batch_payload_bytes=len(canonical(expected)))
        if canonical(history) != original_history:
            raise AssertionError('original history was mutated')
        rows.append(row)
    result = {'schema': 'program-screen/1', 'model_calls': 0, 'measured_tokens': None,
              'correct_cases': sum(row['status'] == 'correct' for row in rows),
              'expected_errors': sum(row['status'] == 'expected_error' for row in rows),
              'new_dependency_cases': sum(bool(row.get('added_dependencies')) for row in rows),
              'cases': rows}
    save(output / 'summary.json', result)
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(output.rglob('*')) if p.is_file()}
    save(output / 'frozen.json', {'files_sha256': manifest})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    result = run(parser.parse_args().output)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, ensure_ascii=False))
