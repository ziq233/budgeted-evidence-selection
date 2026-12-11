"""Read-only replay audit with separately constructed fixture dependency oracles."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.program_resume import runtime, screen


def load(path):
    return runtime._strict_json(Path(path).read_text())


def dependencies(root, family, goal):
    """Expected selectors for these fixtures, without consulting generated plans."""
    file = lambda path: {'kind': 'file', 'path': path}
    result = [file('analysis.py')]
    if family == 'research':
        if goal in {'quality_pass', 'sample_pass', 'mean_score'}:
            config = load(root / 'config.json')
            result += [file('config.json'), file(config['primary'] if config['mode'] == 'primary' else config['secondary'])]
        elif goal == 'no_pending_files':
            result.append({'kind': 'directory_members', 'path': 'pending', 'pattern': '*.csv'})
        elif goal == 'no_pending_jobs':
            result.append({'kind': 'sqlite_select', 'path': 'jobs.sqlite', 'table': 'jobs',
                           'columns': ['id', 'status'], 'where_eq': {'status': 'pending'}})
        else:
            raise AssertionError('unknown research goal')
    elif family == 'batches':
        result.append({'kind': 'directory_members', 'path': 'batches', 'pattern': '*.json'})
        result += [file(path.relative_to(root).as_posix()) for path in sorted((root / 'batches').glob('*.json')) if path.is_file()]
    elif family == 'jobs':
        result += [file('config.json'), {'kind': 'sqlite_select', 'path': 'jobs.sqlite', 'table': 'jobs',
                   'columns': ['id', 'status'], 'where_eq': {'status': load(root / 'config.json')['status']}}]
    else:
        raise AssertionError('unknown task family')
    return sorted(runtime.digest(selector) for selector in result)


def stable(result):
    return {k: v for k, v in result.items() if k != 'elapsed_seconds'}


def audit(output):
    output = Path(output).resolve()
    checks = 0

    def check(condition, label):
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(label)

    protocol, summary = load(output / 'protocol.json'), load(output / 'summary.json')
    manifest = load(output / 'frozen.json')['files_sha256']
    for name, expected in manifest.items():
        path = output / name
        check(path.resolve().is_relative_to(output), 'manifest stays within run')
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'frozen artifact: ' + name)
    for name, expected in protocol['code_sha256'].items():
        check(hashlib.sha256((screen.ROOT / name).read_bytes()).hexdigest() == expected, 'code freeze: ' + name)
    check(protocol['cases'] == [list(case) for case in screen.CASES], 'fixed case list')
    check(len(summary['cases']) == len(screen.CASES), 'no missing cases')
    correct, errors, new_dependencies = 0, 0, 0
    for (family, condition), row in zip(screen.CASES, summary['cases']):
        case = output / f'{family}__{condition}'
        fixture = load(case / 'fixture.json')
        history, checkpoint, goals = fixture['history'], fixture['checkpoint'], fixture['goals']
        history_before = runtime.canonical(history)
        recaptured, original = runtime.capture(case / 'before', 'analysis.py', history, key=screen.KEY)
        check(recaptured == checkpoint, 'checkpoint reconstructed from original files')
        check(stable(original) == stable(load(case / 'capture.json')), 'capture outputs and costs')
        check(row['capture_cost'] == original['cost'], 'summary capture cost')
        check(row['family'] == family and row['condition'] == condition, 'case identity')
        check(original['values'] == screen.oracle(case / 'before', family, original['declared_outputs']), 'capture independent oracle')
        for goal in original['declared_outputs']:
            check(original['dependencies'][goal] == dependencies(case / 'before', family, goal), 'capture dependency oracle')
        try:
            result = runtime.resume(case / 'after', history, checkpoint, goals, key=screen.KEY)
        except Exception as error:
            if type(error).__name__ != screen.ERRORS.get(condition):
                raise
            errors += 1
            check(row['status'] == 'expected_error' and row == load(case / 'error.json'), 'explicit negative result retained')
            check(row['error_type'] == type(error).__name__ and row['message'] == str(error), 'same explicit failure')
            check(row['resume_cost'] == error.resume_cost and row['expression_steps'] == error.resume_steps, 'failure work accounted')
        else:
            check(condition not in screen.ERRORS and row['status'] == 'correct', 'valid success')
            expected = screen.oracle(case / 'after', family, goals)
            check(result['values'] == expected == load(case / 'oracle.json'), 'current independent oracle')
            check(stable(result) == stable(load(case / 'result.json')), 'replay current outputs and observations')
            for goal in goals:
                check(result['dependencies'][goal] == dependencies(case / 'after', family, goal), 'current dependency oracle')
            check(row['changed_outputs'] == result['changed_outputs'], 'changed output summary')
            check(row['added_dependencies'] == screen.selectors(result, 'added_dependencies'), 'new dependency summary')
            check(row['resume_cost'] == result['cost'] and row['expression_steps'] == result['expression_steps'], 'resume work accounted')
            check(row['current_payload_bytes'] == row['strong_batch_payload_bytes'] == len(runtime.canonical(expected)), 'equal batch payload bytes')
            correct += 1
            new_dependencies += bool(result['added_dependencies'])
        check(history_before == runtime.canonical(history), 'archive retained unchanged')
    check(summary['correct_cases'] == correct == 19, 'correct case total')
    check(summary['expected_errors'] == errors == 4, 'negative case total')
    check(summary['new_dependency_cases'] == new_dependencies == 4, 'new dependency case total')
    check(summary['model_calls'] == 0 and summary['measured_tokens'] is None, 'no invented token measurement')
    return {'status': 'pass', 'checks': checks, 'correct_cases': correct, 'expected_errors': errors,
            'new_dependency_cases': new_dependencies, 'model_calls': 0,
            'scope': 'Independent result/dependency oracles for synthetic fixtures, plus replay and hash checks; not a formal proof.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--save')
    args = parser.parse_args()
    result = audit(args.output)
    if args.save:
        with Path(args.save).open('xb') as handle:
            handle.write(runtime.canonical(result) + b'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
