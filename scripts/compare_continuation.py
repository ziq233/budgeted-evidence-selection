"""Frozen, two-task full-summary delivery pilot. Only the run action calls a model."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp
from agentip.continuation_runtime import ContinuationExperiment
from agentip.eee.v4.checkpoint import capture_task
from agentip.eee.v4.verification import verify
from agentip.eee.detector import python_arguments
from agentip.eee.v3.checkpoint import observe
from scripts.compare_environment_resume import digest, inventory, read, save
from scripts.compare_notice_policy import PolicyClient, jsonl, usage_summary, checked_usage

MODEL = 'qwen3.8-2.4t-a95b'
TASKS = {
    'log': {'examples': 'examples/log_resume', 'files': ['requests.jsonl', 'build_index.py', 'query_errors.py'],
            'pause': 'index/events.sqlite3', 'moved': 'storage/current/events.sqlite3', 'verifier': 'log-summary-v1'},
    'sharded': {'examples': 'examples/sharded_resume', 'files': ['part_a.jsonl', 'part_b.jsonl',
                'extract_a.py', 'extract_b.py', 'merge_errors.py'],
                'pause': 'artifacts/a.json', 'moved': 'storage/current/part-a.json', 'verifier': 'sharded-errors-v1'},
}


def source_files():
    return sorted((ROOT / 'agentip').rglob('*.py')) + [
        ROOT / 'scripts/compare_continuation.py', ROOT / 'scripts/resume_task.py',
        ROOT / 'scripts/compare_brief_notice.py', ROOT / 'scripts/compare_notice_policy.py',
        ROOT / 'scripts/compare_environment_resume.py', ROOT / 'tests/test_continuation.py',
        ROOT / 'tests/test_continuation_study.py',
        ROOT / 'tests/test_inline_inspection.py',
        ROOT / 'tests/test_coverage_v4.py',
        ROOT / 'docs/continuation-plan-20261002.md',
        ROOT / 'docs/continuation-rerun-plan-20261002.md',
        *sorted((ROOT / 'examples/sharded_resume').glob('*')), *sorted((ROOT / 'examples/log_resume').glob('*'))]


def assert_frozen(folder, manifest):
    for name, wanted in manifest['source_sha256'].items():
        if digest(ROOT / name) != wanted or digest(folder / 'source' / name) != wanted:
            raise ValueError('Frozen source changed: ' + name)


def assert_checkpoint(folder, task, seed):
    for path, field in ((folder / (task + '-seed/checkpoint.json'), 'checkpoint_sha256'),
                        (folder / (task + '_capture.json'), 'capture_sha256')):
        if digest(path) != seed[field]:
            raise ValueError('Frozen checkpoint changed: ' + str(path))


def phase_usage(api, tools, capture):
    """Include the request issuing the last business command in the execution phase."""
    terminal = [name for name, step in capture['steps'].items()
                if 'incident_summary.json' in step['outputs']]
    if len(terminal) != 1:
        raise ValueError('The pilot requires one final business producer')
    completed = [index for index, event in enumerate(tools) if event['call']['function']['name'] == 'run_command'
                 and event['result'].get('ok') and len(event['result'].get('executed_argv', [])) > 1
                 and python_arguments(event['result']['executed_argv'])
                 and python_arguments(event['result']['executed_argv'])[0] == terminal[0]
                 and not {'-h', '--help'}.intersection(event['result']['executed_argv'])]
    if not completed:
        return {'through_last_business_tokens': None, 'after_last_business_tokens': None}
    calls = [(index, call['id']) for index, event in enumerate(api) for call in
             event.get('response', {}).get('choices', [{}])[0].get('message', {}).get('tool_calls', [])]
    if [call_id for _, call_id in calls] != [event['call']['id'] for event in tools]:
        raise ValueError('Business commands do not map in order to recorded API responses')
    boundary = calls[completed[-1]][0]
    values = [checked_usage(event.get('response', {}).get('usage')) for event in api]
    if any(value is None for value in values):
        return {'through_last_business_tokens': None, 'after_last_business_tokens': None}
    return {'through_last_business_tokens': sum(value['total_tokens'] for value in values[:boundary + 1]),
            'after_last_business_tokens': sum(value['total_tokens'] for value in values[boundary + 1:])}


def collect(folder):
    manifest = read(folder / 'manifest.json')
    assert_frozen(folder, manifest)
    rows, errors, first_requests = [], [], {}
    seed_usage = {name: usage_summary(jsonl(folder / (name + '_seed_api.jsonl')),
                                    name in manifest['seeds']) for name in TASKS}
    for trial in manifest['trials']:
        target = folder / trial['name']
        api, events = jsonl(target / 'resume_api.jsonl'), jsonl(target / 'events.jsonl')
        used = usage_summary(api, bool(api))
        checks, row_errors, state = {}, [], read(target / 'checkpoint.json') if target.exists() else None
        phases = {'through_last_business_tokens': None, 'after_last_business_tokens': None}
        resumed_index = next((i for i, event in enumerate(events)
                              if event['kind'] == 'segment_started' and event.get('mode') == 'environment_v4'), None)
        segment = state['segments'][-1] if state and api else {}
        if api:
            try:
                assert_checkpoint(folder, trial['task'], manifest['seeds'][trial['task']])
                seed_workspace = folder / (trial['task'] + '-seed/workspace')
                spec = TASKS[trial['task']]
                checks['seed_inputs_and_scripts_preserved'] = all(
                    digest(seed_workspace / name) == manifest['source_sha256'][spec['examples'] + '/' + name]
                    for name in spec['files'])
                original = {spec['moved'] if str(path.relative_to(seed_workspace)) == spec['pause'] else
                            str(path.relative_to(seed_workspace)): digest(path)
                            for path in seed_workspace.rglob('*') if path.is_file()}
                checks['initial_files_match_checkpoint'] = original == trial['initial_sha256']
                for event in api:
                    request = event['request']
                    if (request['model'] != MODEL or request['enable_thinking'] is not True
                            or request['temperature'] != 0 or request['max_tokens'] != 8192):
                        raise ValueError('Model request settings changed')
                raw_results = [event for event in events if event['kind'] == 'tool_result']
                if resumed_index is None:
                    raise ValueError('API trace has no continuation segment')
                resumed_tools = [event for event in events[resumed_index:] if event['kind'] == 'tool_result']
                python_tools = [e for e in resumed_tools if e['call']['function']['name'] == 'run_command'
                    and python_arguments(json.loads(e['call']['function']['arguments'])['argv']) is not None]
                checks['target_interpreter'] = all(e['result'].get('executed_argv', [None])[0] == trial['python']
                                                   for e in python_tools)
                tool_messages = [message for message in state['messages'] if message['role'] == 'tool']
                if len(raw_results) != len(tool_messages):
                    raise ValueError('Raw tool events and saved history lengths disagree')
                for event, message in zip(raw_results, tool_messages):
                    if message['tool_call_id'] != event['call']['id']:
                        raise ValueError('Raw tool event order differs from saved history')
                    delivered = json.loads(message['content'])
                    if any(delivered[key] != value for key, value in event['result'].items()):
                        raise ValueError('Raw tool result altered in context')
                checks['raw_tool_results_preserved'] = True
                checks['protected_files_preserved'] = all(digest(target / 'workspace' / name) == wanted
                    for name, wanted in trial['initial_sha256'].items())
                checks['dependency_inventory_preserved'] = inventory(Path(trial['python'])) == trial['packages_before']
                receipts = jsonl(target / 'task_evidence.jsonl')
                last = receipts[-1]
                checks['files_match_final_evidence'] = observe(target / 'workspace', last['files']) == last['files']
                checks['runtime_verified'] = state['status'] == 'finished' and state['task_verified'] and last['verification']['passed']
                independent = verify(target / 'workspace', TASKS[trial['task']]['verifier'], last['locations'])
                checks['independent_result'] = independent['passed']
                capture = read(folder / (trial['task'] + '_capture.json'))
                original_messages = read(folder / (trial['task'] + '-seed/checkpoint.json'))['messages']
                checks['paused_history_preserved'] = state['messages'][:len(original_messages)] == original_messages
                checks['pending_stages_executed'] = all(any(e['result'].get('ok') and
                    len(e['result'].get('executed_argv', [])) > 1 and e['result']['executed_argv'][1] == name
                    and not {'-h', '--help'}.intersection(e['result']['executed_argv']) for e in resumed_tools)
                    for name, step in capture['steps'].items() if not step['observed_success'])
                first = deepcopy(api[0]['request'])
                prefix, packet = first['messages'][-1]['content'].rsplit('\n', 1)
                packet = json.loads(packet)
                packet['evidence_id'] = '<measured-id>'
                first['messages'][-1]['content'] = prefix + '\n' + json.dumps(packet, sort_keys=True)
                first_requests.setdefault(trial['task'], []).append(first)
                event_tokens = sum(checked_usage(e['usage'])['total_tokens'] for e in events[resumed_index:]
                                   if e['kind'] == 'model_response')
                checks['api_event_usage_equal'] = used['complete'] and event_tokens == used['total_tokens']
                phases = phase_usage(api, resumed_tools, capture)
            except Exception as error:
                row_errors.append(type(error).__name__ + ': ' + str(error))
        error_count, reads = None, None
        if resumed_index is not None:
            resumed = events[resumed_index:]
            error_count = sum(e['kind'] == 'tool_result' and not e['result']['ok'] for e in resumed)
            reads = [e for e in resumed if e['kind'] == 'tool_result' and e['call']['function']['name'] == 'read_file'
                     and json.loads(e['call']['function']['arguments'])['path'] == 'incident_summary.json']
        rows.append({**trial, **phases, 'usage': used, 'checks': checks, 'audit_errors': row_errors,
            'successful': bool(checks) and all(checks.values()) and not row_errors,
            'model_calls': segment.get('model_calls'), 'tool_calls': segment.get('tool_calls'),
            'tool_errors': error_count, 'result_reads': len(reads) if reads is not None else None,
            'checker_seconds': segment.get('checker_seconds'),
            'elapsed_seconds': segment.get('elapsed_seconds'), 'verifier_runs': segment.get('verifier_runs'),
            'verifier_reuses': segment.get('verifier_reuses')})
        errors.extend({'trial': trial['name'], 'error': error} for error in row_errors)
        if api and checks and not all(checks.values()):
            errors.append({'trial': trial['name'], 'failed_checks': [name for name, passed in checks.items() if not passed]})
    observed = {task: len(first_requests.get(task, [])) for task in TASKS}
    comparable = (all(all(first == requests[0] for first in requests) for requests in first_requests.values())
                  if all(observed[task] == 4 for task in TASKS) else None)
    if comparable is False:
        errors.append('Initial requests differ beyond their measured evidence IDs')
    groups = []
    for task in TASKS:
        for detail in ('status', 'full'):
            selected = [row for row in rows if row['task'] == task and row['detail'] == detail]
            complete = all(row['status'] == 'finished' and row['usage']['complete'] for row in selected)
            groups.append({'task': task, 'detail': detail, 'planned': len(selected),
                'successful': sum(row['successful'] for row in selected),
                'total_tokens': sum(row['usage']['total_tokens'] for row in selected) if complete else None,
                'known_returned_tokens': sum(row['usage']['known_returned_tokens'] for row in selected),
                'prompt_tokens': sum(row['usage']['prompt_tokens'] for row in selected) if complete else None,
                'completion_tokens': sum(row['usage']['completion_tokens'] for row in selected) if complete else None,
                'after_last_business_tokens': sum(row['after_last_business_tokens'] for row in selected)
                    if complete and all(row['after_last_business_tokens'] is not None for row in selected) else None,
                'model_calls': sum(row['model_calls'] or 0 for row in selected),
                'tool_calls': sum(row['tool_calls'] or 0 for row in selected),
                'result_reads': sum(row['result_reads'] for row in selected) if complete else None,
                'tool_errors': sum(row['tool_errors'] for row in selected) if complete else None})
    summary = {'created_at': timestamp(), 'study': manifest['study'], 'execution_status': manifest['execution_status'],
        'groups': groups, 'seed_usage': seed_usage,
        'known_returned_tokens': sum(value['known_returned_tokens'] for value in seed_usage.values())
            + sum(row['usage']['known_returned_tokens'] for row in rows),
        'unknown_usage_requests': sum(value['unknown_usage_requests'] for value in seed_usage.values())
            + sum(row['usage']['unknown_usage_requests'] for row in rows),
        'initial_requests_observed': observed,
        'initial_requests_equal_except_evidence_id': comparable, 'audit_errors': errors,
        'scope': 'Two synthetic tasks, one model checkpoint per task, two repeats per arm; no stable generalization claim'}
    save(folder / 'results.json', rows)
    save(folder / 'summary.json', summary)
    if errors:
        raise ValueError('Continuation pilot audit failed; see saved summary')
    return summary


def run_study(folder, config_path=ROOT / 'config.local.toml', token_limit=120000, client_factory=PolicyClient):
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError('A positive returned-token soft limit is required')
    config = replace(load_config(config_path), model=MODEL, enable_thinking=True, max_rounds=10)
    config.require_model()
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    budget = {'used': 0, 'limit': token_limit}
    manifest = {'created_at': timestamp(), 'study': 'complete_verified_summary_local_pilot',
        'protocol_revision': '20261002-rerun1', 'plan': 'docs/continuation-rerun-plan-20261002.md',
        'model': config.public_model(), 'token_limit': token_limit, 'token_limit_type': 'soft; last request may overshoot',
        'source_sha256': {}, 'seeds': {}, 'trials': [], 'execution_status': 'preparing'}
    for task in TASKS:
        for index, detail in enumerate(('status', 'full', 'full', 'status')):
            manifest['trials'].append({'name': f'{task}-trial-{index+1}', 'task': task, 'detail': detail,
                                       'status': 'unstarted'})
    save(folder / 'manifest.json', manifest)
    active = seed_active = None
    phase = {'kind': 'freeze_sources'}
    try:
        for source in source_files():
            name = str(source.relative_to(ROOT))
            target = folder / 'source' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest['source_sha256'][name] = digest(source)
        save(folder / 'manifest.json', manifest)
        for task, spec in TASKS.items():
            phase = {'kind': 'seed_generation', 'task': task}
            assert_frozen(folder, manifest)
            python = folder / (task + '-seed-venv/bin/python')
            venv.EnvBuilder(with_pip=False).create(python.parent.parent)
            seed_name = task + '-seed'
            seed_active = task
            manifest['seeds'][task] = {'status': 'running'}
            save(folder / 'manifest.json', manifest)
            print('Starting new checkpoint: ' + task, flush=True)
            examples = ROOT / spec['examples']
            client = client_factory(config, folder / (task + '_seed_api.jsonl'), budget)
            Experiment(config, folder, client).start(seed_name, python, (examples / 'task.md').read_text(),
                [examples / name for name in spec['files']], pause_after_file=spec['pause'])
            state = read(folder / seed_name / 'checkpoint.json')
            phase = {'kind': 'task_capture', 'task': task}
            if any(digest(folder / seed_name / 'workspace' / name) != digest(examples / name)
                   for name in spec['files']):
                raise ValueError('Seed input or script changed: ' + task)
            capture = capture_task(state, folder / seed_name / 'workspace')
            save(folder / (task + '_capture.json'), capture)
            manifest['seeds'][task].update(checkpoint_sha256=digest(folder / seed_name / 'checkpoint.json'),
                capture_sha256=digest(folder / (task + '_capture.json')))
            save(folder / 'manifest.json', manifest)
            if capture['unknown']:
                raise ValueError('Model checkpoint contains unresolved effects: ' + repr(capture['unknown'])
                                 + '; command diagnostics: ' + repr(capture['unknown_details']))
            manifest['seeds'][task] = {'status': 'paused', 'checkpoint_sha256': digest(folder / seed_name / 'checkpoint.json'),
                'capture_sha256': digest(folder / (task + '_capture.json'))}
            seed_active = None
            for trial in [item for item in manifest['trials'] if item['task'] == task]:
                phase = {'kind': 'prepare_trial', 'task': task, 'trial': trial['name']}
                fork_run(folder, seed_name, trial['name'])
                workspace = folder / trial['name'] / 'workspace'
                (workspace / spec['moved']).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(workspace / spec['pause'], workspace / spec['moved'])
                python = folder / trial['name'] / 'venv/bin/python'
                venv.EnvBuilder(with_pip=False).create(python.parent.parent)
                trial.update(python=str(python), packages_before=inventory(python),
                    initial_sha256={str(path.relative_to(workspace)): digest(path)
                                    for path in workspace.rglob('*') if path.is_file()})
            save(folder / 'manifest.json', manifest)
        for trial in manifest['trials']:
            phase = {'kind': 'continue_trial', 'task': trial['task'], 'trial': trial['name']}
            active = trial
            assert_frozen(folder, manifest)
            assert_checkpoint(folder, trial['task'], manifest['seeds'][trial['task']])
            if any(digest(folder / trial['name'] / 'workspace' / name) != wanted
                   for name, wanted in trial['initial_sha256'].items()):
                raise ValueError('Prepared input changed before trial')
            trial['status'] = manifest['execution_status'] = 'running'
            save(folder / 'manifest.json', manifest)
            print('Starting ' + trial['name'] + ' (' + trial['detail'] + ')', flush=True)
            client = client_factory(config, folder / trial['name'] / 'resume_api.jsonl', budget)
            result = ContinuationExperiment(config, folder, client).resume_task(trial['name'], Path(trial['python']),
                read(folder / (trial['task'] + '_capture.json')), ['storage'], TASKS[trial['task']]['verifier'], trial['detail'])
            trial['status'] = result['status']
            save(folder / 'manifest.json', manifest)
            print('Finished ' + trial['name'] + '; cumulative returned tokens=' + str(budget['used']), flush=True)
        manifest['execution_status'] = 'finished'
        save(folder / 'manifest.json', manifest)
        phase = {'kind': 'audit_results'}
        return collect(folder)
    except Exception as error:
        if active is not None and phase['kind'] == 'continue_trial':
            active['status'] = 'failed'
        if seed_active is not None:
            manifest['seeds'][seed_active]['status'] = 'failed'
        manifest['execution_status'] = 'interrupted'
        save(folder / 'manifest.json', manifest)
        save(folder / 'interrupted.json', {'error_type': type(error).__name__, 'error': config.redact(str(error)),
            'known_returned_tokens': budget['used'], 'phase': phase, 'no_retry': True})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'collect'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.local.toml')
    parser.add_argument('--token-limit', type=int, default=120000)
    args = parser.parse_args()
    result = run_study(args.out, args.config, args.token_limit) if args.action == 'run' else collect(args.out.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
