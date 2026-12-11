"""Offline syntax coverage and original-checkpoint replay. Never loads model credentials."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from agentip.eee.v4.checkpoint import capture_task
from agentip.eee.v4.session import TaskSession
from agentip.tools import ToolExecutor
from agentip.runtime import timestamp
from scripts.compare_continuation import TASKS
from test_continuation import B, tool
from test_coverage_v4 import coverage_rows, fixture_files


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def preserved_files(original):
    return {str(path.relative_to(original)): digest(path) for path in original.rglob('*') if path.is_file()
        and not any(part in ('__pycache__', 'source') or part.endswith('-venv') or part == 'venv'
                    for part in path.relative_to(original).parts)}


def append_history(state, action, result):
    state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [action]},
        {'role': 'tool', 'tool_call_id': action['id'], 'content': json.dumps(result)}]


def run(output, original):
    output.mkdir(parents=True, exist_ok=False)
    preserved = preserved_files(original)
    fixtures = output / 'syntax-fixtures'
    fixtures.mkdir()
    fixture_files(fixtures)
    rows = coverage_rows(fixtures)
    save(output / 'syntax_cases.json', rows)
    if not all(row['passed'] for row in rows):
        raise ValueError('Syntax coverage failed; see syntax_cases.json')
    scenarios = []
    for task, spec in TASKS.items():
        seed = original / (task + '-seed')
        original_state = json.loads((seed / 'checkpoint.json').read_text())
        raw = 'requests.jsonl' if task == 'log' else 'part_b.jsonl'
        code = "from pathlib import Path; import hashlib; print(hashlib.sha256(Path(" + repr(raw) + ").read_bytes()).hexdigest())"
        for style in ('direct', 'inline', 'script', 'external_change', 'unknown_success'):
            folder = output / (task + '-' + style)
            folder.mkdir()
            paused = folder / 'pause'
            shutil.copytree(seed / 'workspace', paused)
            state = deepcopy(original_state)
            preflight = []
            if style == 'script':
                (paused / 'check_inputs.py').write_text(code + '\n')
                action = tool('read_file', path='check_inputs.py')
                result = ToolExecutor(Path(state['segments'][-1]['python']), paused, 20).execute(action)
                if not result['ok']:
                    raise RuntimeError(result)
                append_history(state, action, result)
                preflight.append(result)
            capture = capture_task(state, paused)
            save(folder / 'capture.json', capture)
            if capture['unknown']:
                raise ValueError('Original checkpoint remains unknown: ' + repr(capture['unknown']))
            target = folder / 'resumed'
            shutil.copytree(paused, target)
            destination = target / spec['moved']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(target / spec['pause'], destination)
            session = TaskSession(capture, target, B, ['.'], spec['verifier'])
            initial = session.prepare()
            inspections = ([['cat', raw], ['wc', '-l', raw]] if style == 'direct' else
                           [['python3', '-c', code]] if style == 'inline' else
                           [['python', 'check_inputs.py']] if style == 'script' else [])
            executions = []

            def execute(argv):
                action = tool('run_command', argv=argv)
                session.before_tool(action)
                result = ToolExecutor(B, target, 20).execute(action)
                executions.append({'argv': argv, 'result': result})
                if not result['ok']:
                    raise RuntimeError(result)
                session.record_result(action, result)
                return session.refresh('offline_tool_boundary')

            receipt = initial
            for argv in inspections:
                receipt = execute(argv)
            if style == 'external_change':
                with (target / raw).open('a') as handle:
                    handle.write('\n')
                receipt = session.refresh('external_change_after_notice')
                passed = ('protected_file_changed:' + raw in receipt['blocked']
                          and not receipt['ready_commands'] and receipt['verification'] is None)
            elif style == 'unknown_success':
                receipt = execute(['python', '-c', "print(eval('1+1'))"])
                passed = bool(receipt['unknown']) and not receipt['ready_commands'] and receipt['verification'] is None
            else:
                count = 0
                while receipt['pending_steps'] and receipt['ready_commands']:
                    count += 1
                    if count > 3:
                        raise RuntimeError('Offline replay exceeds the known business-stage bound')
                    receipt = execute(receipt['ready_commands'][0]['argv'])
                receipt = session.refresh('final_verification_reuse')
                passed = (not receipt['pending_steps'] and not receipt['blocked'] and not receipt['unknown']
                          and receipt['verification'] is not None and receipt['verification']['passed']
                          and receipt['verification']['summary']['total_errors'] == (5 if task == 'log' else 6))
            save(folder / 'executions.json', executions)
            save(folder / 'receipt.json', receipt)
            scenarios.append({'task': task, 'style': style, 'passed': passed, 'new_model_requests': 0,
                'original_checkpoint_sha256': digest(seed / 'checkpoint.json'),
                'original_history_sha256': capture_task(original_state, seed / 'workspace')['history_sha256'],
                'capture_unknown': capture['unknown'],
                'business_stages_at_pause': len(capture['steps']),
                'initial_locations': initial['locations'],
                'verification': receipt['verification'], 'blocked': receipt['blocked'], 'unknown': receipt['unknown'],
                'actual_tool_executions_after_switch': len(executions),
                'verifier_runs': session.verifier_runs, 'verifier_reuses': session.verifier_reuses,
                'preflight_tool_executions': len(preflight)})
            save(output / 'scenarios.json', scenarios)
            if not passed:
                raise ValueError('Offline scenario failed: ' + task + '/' + style)
    if preserved != preserved_files(original):
        raise RuntimeError('Historical experiment files changed during offline coverage')
    source = {str(path.relative_to(ROOT)): digest(path) for path in
              list((ROOT / 'agentip/eee/v4').glob('*.py')) +
              [ROOT / 'scripts/check_coverage_v4.py', ROOT / 'tests/test_coverage_v4.py']}
    summary = {'created_at': timestamp(), 'mode': 'offline_static_cases_and_actual_local_tool_replay',
        'real_model_requests': 0, 'real_model_tokens': 0,
        'matrix_scope': 'Curated finite syntax, not a population coverage rate or an arbitrary-code guarantee',
        'syntax_cases': len(rows), 'syntax_passed': sum(row['passed'] for row in rows),
        'positive_cases': sum(row['expected'] == 'supported' for row in rows),
        'negative_cases': sum(row['expected'] == 'unknown' for row in rows),
        'domains': {domain: {'cases': len([r for r in rows if r['domain'] == domain]),
                    'passed': sum(r['passed'] for r in rows if r['domain'] == domain)}
                    for domain in ('inline', 'command', 'dependencies')},
        'offline_scenarios': len(scenarios), 'offline_passed': sum(row['passed'] for row in scenarios),
        'positive_replays': sum(row['style'] in ('direct', 'inline', 'script') for row in scenarios),
        'negative_scenarios': sum(row['style'] in ('external_change', 'unknown_success') for row in scenarios),
        'original_files_preserved': len(preserved), 'original': str(original),
        'source_sha256': source, 'scenarios': scenarios,
        'limitations': ['Exactly two existing business verification contracts',
            'Unknown custom functions, external state, positional argparse and dynamic content paths remain explicit',
            'Syntax-effect classification is not binary provenance or a security sandbox',
            'Observations are finite snapshots, not atomic filesystem transactions',
            'No real-model continuation or token-saving estimate in this offline run']}
    save(output / 'report.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original', type=Path, default=ROOT / 'runs/continuation-a95b-20261002-rerun1')
    args = parser.parse_args()
    report = run(args.output.resolve(), args.original.resolve())
    print(json.dumps({key: report[key] for key in ('syntax_cases', 'syntax_passed', 'offline_scenarios',
        'offline_passed', 'real_model_requests')}, ensure_ascii=False))
