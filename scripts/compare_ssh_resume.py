"""A fixed four-resume Mac-to-Linux SSH pilot. No retry, fallback, or old edits."""
import argparse
import base64
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp
from agentip.ssh_runtime import RemoteExperiment, COMMON_REMOTE_NOTICE
from agentip.ssh_transport import SshTransport
from scripts.compare_brief_notice import assert_sources
from scripts.compare_environment_resume import digest, read, save, inventory, events_for_segment
from scripts.compare_log_resume import EXAMPLES, INPUTS, OLD_INDEX, NEW_INDEX, validate
from scripts.compare_notice_policy import PolicyClient, assert_seed, jsonl, phase_metrics, usage_summary, source_files as old_sources

MODEL = 'qwen3.8-max-0902'
STUDY = 'ssh-resume-pilot-20260927'


def packed(path):
    return {'base64': base64.b64encode(path.read_bytes()).decode(), 'sha256': digest(path)}


def plan():
    return [{'name': 'trial-' + str(i + 1).zfill(2), 'mode': mode, 'repeat': repeat,
             'execution_status': 'unstarted'} for i, (repeat, mode) in enumerate(
                 [(1, 'baseline'), (1, 'notice'), (2, 'notice'), (2, 'baseline')])]


def collect(folder):
    manifest = read(folder / 'manifest.json')
    seed_state_path = folder / 'seed/checkpoint.json'
    seed_state = read(seed_state_path) if seed_state_path.exists() else None
    rows, normalized = [], []
    for trial in manifest['trials']:
        row = dict(trial)
        target = folder / row['name']
        calls = jsonl(target / 'resume_api.jsonl')
        row['usage'] = usage_summary(calls, bool(calls))
        row['success'] = row['execution_status'] == 'finished' and row.get('validation') and all(row['validation'].values())
        row['success'] = bool(row['success'])
        if calls:
            events = events_for_segment(target)
            row['phase'] = phase_metrics(events)
            notice_path = target / 'notice.json'
            notice = read(notice_path) if notice_path.exists() else None
            expected = COMMON_REMOTE_NOTICE + ('\n' + notice['text'] if notice else '')
            first = deepcopy(calls[0]['request'])
            if first['messages'] != seed_state['messages'] + [{'role': 'user', 'content': expected}]:
                raise ValueError('First request history mismatch')
            if row['mode'] == 'baseline' and notice is not None:
                raise ValueError('Baseline received a notice')
            if row['mode'] == 'notice' and notice is None:
                raise ValueError('Notice arm missing measured notice')
            for call in calls:
                request = call['request']
                if request['messages'][:len(first['messages'])] != first['messages']:
                    raise ValueError('History prefix changed')
                if notice and sum(str(m.get('content', '')).count(notice['text']) for m in request['messages']) != 1:
                    raise ValueError('Notice missing or duplicated')
            first['messages'][-1]['content'] = COMMON_REMOTE_NOTICE
            normalized.append(first)
            row['events_sha256'] = digest(target / 'events.jsonl')
            row['api_sha256'] = digest(target / 'resume_api.jsonl')
        rows.append(row)
    if normalized and any(r != normalized[0] for r in normalized):
        raise ValueError('First requests differ beyond notification')
    seed_usage = usage_summary(jsonl(folder / 'seed_api.jsonl'), (folder / 'seed_api.jsonl').exists())
    def group(items):
        return {'planned': len(items), 'successful': sum(r['success'] for r in items),
                'finished': sum(r['execution_status'] == 'finished' for r in items),
                'failed': sum(r['execution_status'] == 'failed' for r in items),
                'unstarted': sum(r['execution_status'] in ('unstarted', 'prepared') for r in items),
                'known_returned_tokens': sum(r['usage']['known_returned_tokens'] for r in items),
                'api_attempts': sum(r['usage']['api_attempts'] for r in items),
                'unknown_usage_requests': sum(r['usage']['unknown_usage_requests'] for r in items),
                'tokens_to_first_query': sum(r.get('phase', {}).get('tokens_to_first_query') or 0 for r in items)
                    if all(r.get('phase', {}).get('tokens_to_first_query') is not None for r in items) else None,
                'later_tokens': sum(r['phase']['later_tokens'] for r in items)
                    if all(r.get('phase', {}).get('later_tokens') is not None for r in items) else None,
                'tool_errors': sum(r.get('phase', {}).get('tool_errors', 0) for r in items),
                'pre_query_checks': sum(len(r.get('phase', {}).get('pre_query_checks', [])) for r in items),
                'post_query_checks': sum(len(r.get('phase', {}).get('post_query_checks', [])) for r in items)}
    summary = {'stage': 'ssh_pilot', 'execution_status': manifest['execution_status'],
               'overall': group(rows), 'groups': {mode: group([r for r in rows if r['mode'] == mode]) for mode in ('baseline', 'notice')},
               'seed_usage': seed_usage, 'known_returned_tokens': seed_usage['known_returned_tokens'] + sum(r['usage']['known_returned_tokens'] for r in rows),
               'normalized_first_requests_equal': bool(normalized), 'limits': 'One task, one checkpoint; two repeats per arm; descriptive pilot only.'}
    save(folder / 'results.json', rows)
    save(folder / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run(folder, host, key, token_limit=120000):
    folder = folder.resolve()
    config = replace(load_config(), model=MODEL, enable_thinking=True, max_rounds=14)
    config.require_model()
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError('Invalid soft token limit')
    folder.mkdir(parents=True, exist_ok=False)
    budget = {'used': 0, 'limit': token_limit}
    manifest = {'study': STUDY, 'stage': 'ssh_pilot', 'created_at': timestamp(), 'model': config.public_model(),
                'temperature': 0, 'max_tokens': 8192, 'max_rounds': 14, 'token_budget': token_limit,
                'budget_type': 'Returned-token soft limit; checked before request; last request can overshoot',
                'server': host, 'source_sha256': {}, 'trials': plan(), 'seed_status': 'unstarted',
                'execution_status': 'preparing', 'common_remote_notice': COMMON_REMOTE_NOTICE,
                'scope': 'One new Mac checkpoint; same task resumes on Linux via SSH; relocated index in both arms',
                'authentication': 'Dedicated non-root forced-command key; secrets stay outside trial files',
                'transport': 'One SSH connection per RPC, no connection sharing or retries'}
    save(folder / 'manifest.json', manifest)
    active, failure = None, None
    try:
        sources = list(dict.fromkeys([*old_sources(), ROOT / 'scripts/ssh_worker.py', Path(__file__).resolve(),
                    ROOT / 'tests/test_ssh_resume.py', ROOT / 'docs/ssh-pilot-plan-20260927.md']))
        for source in sources:
            relative = source.relative_to(ROOT)
            target = folder / 'source' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest['source_sha256'][str(relative)] = digest(source)
        preflight = SshTransport(host, key, folder / 'preflight_ssh.jsonl')
        identity = preflight.call('identity')
        if identity['euid'] == 0 or identity['system'] != 'Linux' or identity['worker_sha256'] != digest(ROOT / 'scripts/ssh_worker.py'):
            raise ValueError('Wrong remote identity or worker source')
        manifest['remote_identity'] = identity
        active = 'seed'
        manifest['seed_status'] = 'running'
        save(folder / 'manifest.json', manifest)
        python = folder / 'seed-venv/bin/python'
        venv.EnvBuilder(with_pip=True).create(python.parent.parent)
        before = inventory(python)
        client = PolicyClient(config, folder / 'seed_api.jsonl', budget)
        print('Starting new Mac checkpoint', flush=True)
        Experiment(config, folder, client).start('seed', python, (EXAMPLES / 'task.md').read_text(),
                                                [EXAMPLES / name for name in INPUTS], pause_after_file=OLD_INDEX)
        assert_seed(folder / 'seed', config)
        if inventory(python) != before:
            raise ValueError('Seed packages changed')
        seed = folder / 'seed/workspace'
        manifest.update(seed_status='ready', seed_checkpoint_sha256=digest(folder / 'seed/checkpoint.json'),
                        seed_packages=before, seed_environment=read(folder / 'seed/checkpoint.json')['environment'])
        save(folder / 'manifest.json', manifest)
        files = {name: packed(seed / name) for name in INPUTS}
        files[NEW_INDEX] = packed(seed / OLD_INDEX)
        # Every arm uses the same target package inventory. Mac/Linux pip versions may differ.
        target_packages = None
        for row in manifest['trials']:
            active = row['name']
            fork_run(folder, 'seed', row['name'])
            target = folder / row['name']
            transport = SshTransport(host, key, target / 'ssh_calls.jsonl')
            started = time.perf_counter()
            initial = transport.call('prepare', study=STUDY, trial=row['name'], files=files)
            row.update(execution_status='prepared', remote_before=initial, preparation_seconds=time.perf_counter() - started)
            if initial['euid'] == 0 or initial['files'] != {name: value['sha256'] for name, value in files.items()}:
                raise ValueError('Remote fixture mismatch')
            if target_packages is None:
                target_packages = initial['packages']
            elif initial['packages'] != target_packages:
                raise ValueError('Target package inventories differ')
            save(folder / 'manifest.json', manifest)
        for row in manifest['trials']:
            active = row['name']
            target = folder / row['name']
            assert_sources(folder, manifest)
            transport = SshTransport(host, key, target / 'ssh_calls.jsonl')
            current = transport.call('inspect', study=STUDY, trial=row['name'])
            if current != row['remote_before']:
                raise ValueError('Fixture changed before trial')
            row.update(execution_status='running', started_at=timestamp())
            manifest['execution_status'] = 'running'
            save(folder / 'manifest.json', manifest)
            notice = {'index_sha256': digest(seed / OLD_INDEX), 'query_sha256': digest(seed / 'query_errors.py')} if row['mode'] == 'notice' else None
            print('Starting ' + row['name'] + ' ' + row['mode'], flush=True)
            row['segment'] = RemoteExperiment(config, folder, PolicyClient(config, target / 'resume_api.jsonl', budget)).resume_remote(
                row['name'], transport, STUDY, row['name'], current['python'], notice)
            after = transport.call('inspect', study=STUDY, trial=row['name'])
            row['remote_after'] = after
            outputs = transport.call('export', study=STUDY, trial=row['name'], paths=[*INPUTS, NEW_INDEX, 'incident_summary.json'])
            local = target / 'remote_workspace'
            local.mkdir()
            for relative, value in outputs.items():
                path = local / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(base64.b64decode(value['base64'], validate=True))
                if digest(path) != value['sha256'] or digest(path) != after['files'][relative]:
                    raise ValueError('Downloaded artifact hash mismatch')
            checks, errors = validate(local, seed, NEW_INDEX)
            checks['remote_inputs_unchanged'] = all(after['files'].get(name) == value for name, value in current['files'].items())
            checks['remote_index_unique'] = sorted(p for p in after['files'] if p.endswith('.sqlite3')) == [NEW_INDEX]
            checks['remote_packages_unchanged'] = after['packages'] == current['packages']
            checks['remote_non_root'] = after['euid'] == identity['euid'] != 0
            row.update(validation=checks, validation_errors=errors)
            if errors or not all(checks.values()):
                raise ValueError('Artifact or environment validation failed')
            row.update(execution_status='finished', ended_at=timestamp())
            save(folder / 'manifest.json', manifest)
            print('Finished ' + row['name'] + '; returned tokens=' + str(budget['used']), flush=True)
        if preflight.call('identity') != identity:
            raise ValueError('Worker identity changed')
        assert_sources(folder, manifest)
        manifest.update(execution_status='finished', known_returned_tokens=budget['used'])
        save(folder / 'manifest.json', manifest)
    except Exception as error:
        failure = error
        manifest.update(execution_status='interrupted', known_returned_tokens=budget['used'])
        if active == 'seed':
            manifest['seed_status'] = 'failed'
        elif active:
            next(r for r in manifest['trials'] if r['name'] == active)['execution_status'] = 'failed'
        save(folder / 'manifest.json', manifest)
        save(folder / 'interrupted.json', {'active': active, 'at': timestamp(), 'error_type': type(error).__name__,
                                         'error': config.redact(str(error)), 'known_returned_tokens': budget['used']})
        raise
    finally:
        try:
            collect(folder)
        except Exception as error:
            save(folder / 'collection_error.json', {'error_type': type(error).__name__,
                                                   'error': config.redact(str(error))})
            if failure is None:
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'collect'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--host', default='47.102.44.142')
    parser.add_argument('--key', type=Path, default=Path.home() / '.ssh/agentip_research_20260927')
    parser.add_argument('--token-limit', type=int, default=120000)
    args = parser.parse_args()
    run(args.out, args.host, args.key, args.token_limit) if args.action == 'run' else collect(args.out.resolve())
