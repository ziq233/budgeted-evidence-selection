"""Small, fixed-model local v3 pilot. No retries, fallback, or historical edits."""
import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.runtime import Experiment, fork_run, timestamp
from agentip.evidence_runtime import EvidenceExperiment
from agentip.eee.v3.checkpoint import build_checkpoint, history_digest
from scripts.compare_brief_notice import COMMON_NOTICE, assert_sources
from scripts.compare_environment_resume import digest, inventory, read, save, events_for_segment
from scripts.compare_log_resume import EXAMPLES, INPUTS, OLD_INDEX, NEW_INDEX, validate
from scripts.compare_notice_content import ContentClient
from scripts.compare_notice_policy import PolicyClient, assert_seed, jsonl, phase_metrics, source_files as old_sources, usage_summary

MODEL = 'qwen3.8-2.4t-a95b'
MODES = ('baseline', 'legacy_full', 'evidence_v3', 'evidence_v3_verify')


def trial_plan():
    return [{'name': f'trial-{repeat}-{position + 1}', 'mode': mode, 'repeat': repeat,
             'position': position, 'execution_status': 'unstarted'}
            for repeat, order in ((1, MODES), (2, tuple(reversed(MODES))))
            for position, mode in enumerate(order)]


def sources():
    return list(dict.fromkeys([*old_sources(), ROOT / 'scripts/compare_notice_content.py',
        Path(__file__), ROOT / 'tests/test_evidence_v3.py', ROOT / 'tests/test_evidence_v3_study.py',
        ROOT / 'docs/evidence-v3-a95b-plan-20260927.md']))


def collect(folder):
    manifest = read(folder / 'manifest.json')
    errors, rows, normalized = [], [], []
    try:
        assert_sources(folder, manifest)
    except Exception as error:
        errors.append(str(error))
    seed_api = jsonl(folder / 'seed_api.jsonl')
    seed_usage = usage_summary(seed_api, bool(seed_api))
    seed_state = read(folder / 'seed/checkpoint.json') if (folder / 'seed/checkpoint.json').exists() else None
    capture = read(folder / 'capture_v3.json') if (folder / 'capture_v3.json').exists() else None
    for trial in manifest['trials']:
        target = folder / trial['name']
        api = jsonl(target / 'resume_api.jsonl')
        started = trial['execution_status'] in ('running', 'failed', 'finished')
        usage = usage_summary(api, started)
        events = events_for_segment(target) if started and (target / 'events.jsonl').exists() else []
        phase = phase_metrics(events)
        state = read(target / 'checkpoint.json') if started and (target / 'checkpoint.json').exists() else None
        notice_path = target / ('notice_v3.json' if trial['mode'].startswith('evidence') else 'notice.json')
        notice = read(notice_path) if notice_path.exists() else None
        validation, validation_errors = ({}, [])
        if started:
            validation, validation_errors = validate(target / 'workspace', folder / 'seed/workspace', NEW_INDEX)
        row_errors = []
        try:
            if api:
                first = deepcopy(api[0]['request'])
                expected = COMMON_NOTICE + ('\n' + notice['text'] if notice else '')
                if first['messages'][:-1] != seed_state['messages'] or first['messages'][-1] != {'role': 'user', 'content': expected}:
                    raise ValueError('First request does not equal the seed history plus intended notice')
                if trial['mode'] == 'baseline' and notice or trial['mode'] != 'baseline' and not notice:
                    raise ValueError('Notice present in the wrong arm or missing')
                for request in api:
                    payload = request['request']
                    if any(payload[key] != expected_value for key, expected_value in {
                        'model': MODEL, 'enable_thinking': True, 'temperature': 0,
                        'max_tokens': 8192, 'parallel_tool_calls': False, 'stream': False}.items()):
                        raise ValueError('Request configuration differs from frozen settings')
                    if notice and sum(str(m.get('content', '')).count(notice['text']) for m in payload['messages']) != 1:
                        raise ValueError('Initial notice absent or duplicated')
                first['messages'][-1]['content'] = COMMON_NOTICE
                normalized.append(first)
                if usage['complete'] and usage['total_tokens'] != phase['event_total_tokens']:
                    raise ValueError('API usage and runtime events disagree')
            if started and inventory(Path(trial['python'])) != trial['packages_before']:
                raise ValueError('Dependency inventory changed')
            if capture and capture['history_sha256'] != history_digest(seed_state['messages']):
                raise ValueError('Capture history changed')
            if trial['mode'].startswith('evidence') and api:
                receipts = jsonl(target / 'evidence_v3.jsonl')
                if any(r['detector_database_rows_read'] != 0 for r in receipts):
                    raise ValueError('Environment detector read business records')
                expected_verifier = 'log-summary-v1' if trial['mode'].endswith('_verify') else None
                if any(r['verification_contract'] != expected_verifier for r in receipts):
                    raise ValueError('Wrong business verification contract')
                if any(r['verification'] is not None and not r['next_step_executed'] for r in receipts):
                    raise ValueError('Business verification ran before task execution')
                if trial['execution_status'] == 'finished' and expected_verifier and not state['task_verified']:
                    raise ValueError('Verifier arm completed without verification')
        except Exception as error:
            row_errors.append(type(error).__name__ + ': ' + str(error))
        errors.extend({'trial': trial['name'], 'error': error} for error in row_errors)
        segment = state['segments'][-1] if state else {}
        rows.append({**trial, 'usage': usage, 'phase': phase, 'validation': validation,
            'validation_errors': validation_errors, 'audit_errors': row_errors,
            'successful': trial['execution_status'] == 'finished' and bool(validation) and all(validation.values()) and not validation_errors,
            'elapsed_seconds': segment.get('elapsed_seconds'), 'checker_seconds': segment.get('checker_seconds'),
            'legacy_detector_seconds': notice.get('seconds') if notice and trial['mode'] == 'legacy_full' else None,
            'initial_notice_characters': len(notice['text']) if notice else 0,
            'task_verified_by_runtime': state.get('task_verified', False) if state else False,
            'additional_evidence_deliveries': sum(e['kind'] == 'tool_evidence_delivered' for e in events)})
    if normalized and any(request != normalized[0] for request in normalized):
        errors.append('Normalized first requests differ between arms')
    if capture and manifest['seed'].get('capture_sha256') != digest(folder / 'capture_v3.json'):
        errors.append('Capture digest differs from manifest')
    if manifest['seed'].get('checkpoint_sha256') and digest(folder / 'seed/checkpoint.json') != manifest['seed']['checkpoint_sha256']:
        errors.append('Seed checkpoint changed')
    for record in seed_api:
        if record['request']['model'] != MODEL or record['request']['enable_thinking'] is not True:
            errors.append('Seed model settings differ')
    groups = {}
    for mode in MODES:
        subset = [r for r in rows if r['mode'] == mode]
        complete = all(r['execution_status'] == 'finished' and r['usage']['complete'] for r in subset)
        groups[mode] = {'planned': len(subset), 'successful': sum(r['successful'] for r in subset),
            'finished': sum(r['execution_status'] == 'finished' for r in subset),
            'total_tokens': sum(r['usage']['total_tokens'] for r in subset) if complete else None,
            'known_returned_tokens': sum(r['usage']['known_returned_tokens'] for r in subset),
            'tokens_to_first_query': sum(r['phase']['tokens_to_first_query'] for r in subset)
                if complete and all(r['phase']['tokens_to_first_query'] is not None for r in subset) else None,
            'api_attempts': sum(r['usage']['api_attempts'] for r in subset),
            'pre_query_checks': sum(len(r['phase']['pre_query_checks']) for r in subset),
            'post_query_checks': sum(len(r['phase']['post_query_checks']) for r in subset),
            'repeat_queries': sum(r['phase']['repeat_queries'] for r in subset),
            'tool_errors': sum(r['phase']['tool_errors'] for r in subset),
            'elapsed_seconds': sum(r['elapsed_seconds'] for r in subset) if complete else None}
    summary = {'created_at': timestamp(), 'study': manifest['study'], 'model': manifest['model'],
        'execution_status': manifest.get('execution_status'), 'groups': groups, 'seed_usage': seed_usage,
        'known_returned_tokens': seed_usage['known_returned_tokens'] + sum(r['usage']['known_returned_tokens'] for r in rows),
        'unknown_usage_requests': seed_usage['unknown_usage_requests'] + sum(r['usage']['unknown_usage_requests'] for r in rows),
        'audit_errors': errors, 'normalized_first_requests_equal': bool(normalized) and all(r == normalized[0] for r in normalized),
        'notes': ['One model-generated checkpoint, two repeats per arm, one synthetic local task; not SSH or generalization evidence.',
                  'v3 is a bundle of scoped evidence, candidate command, invalidation and notifications; not a wording-only ablation.',
                  'All prompt tokens include repeated history and notice; cache and reasoning counts are subsets, not additional tokens.',
                  'Post-query checks are a broad tool category, not automatically unnecessary checks.']}
    save(folder / 'results.json', rows)
    save(folder / 'summary.json', summary)
    if errors:
        raise ValueError('Pilot audit failed; see summary.json and results.json')
    return summary


def run_study(folder, config_path=ROOT / 'config.local.toml', token_limit=250000):
    folder = folder.resolve()
    config = replace(load_config(config_path), model=MODEL, enable_thinking=True, max_rounds=14)
    config.require_model()
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError('Token limit must be a positive integer')
    folder.mkdir(parents=True, exist_ok=False)
    budget = {'used': 0, 'limit': token_limit}
    manifest = {'created_at': timestamp(), 'study': 'evidence_v3_a95b_local_pilot',
        'stage': 'pilot', 'model': config.public_model(), 'temperature': 0, 'max_tokens': 8192,
        'max_rounds': 14, 'token_budget': token_limit, 'token_budget_type': 'soft returned tokens; last request may overshoot',
        'source_sha256': {}, 'seed': {'execution_status': 'unstarted'}, 'trials': trial_plan(),
        'no_retries_or_fallback': True, 'search_roots': ['.'], 'scenario': 'relocated',
        'verifier': 'log-summary-v1 only in evidence_v3_verify', 'execution_status': 'preparing'}
    save(folder / 'manifest.json', manifest)
    active = None
    try:
        for source in sources():
            relative = source.relative_to(ROOT)
            target = folder / 'source' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest['source_sha256'][str(relative)] = digest(source)
        save(folder / 'manifest.json', manifest)
        active = 'seed'
        python = folder / 'seed-venv/bin/python'
        venv.EnvBuilder(with_pip=False).create(python.parent.parent)
        packages = inventory(python)
        manifest['seed'].update(execution_status='running', python=str(python), packages_before=packages)
        save(folder / 'manifest.json', manifest)
        assert_sources(folder, manifest)
        print('Starting seed with ' + MODEL, flush=True)
        client = PolicyClient(config, folder / 'seed_api.jsonl', budget)
        Experiment(config, folder, client).start('seed', python, (EXAMPLES / 'task.md').read_text(),
            [EXAMPLES / name for name in INPUTS], pause_after_file=OLD_INDEX)
        state = assert_seed(folder / 'seed', config)
        if inventory(python) != packages:
            raise ValueError('Seed changed its dependency inventory')
        capture = build_checkpoint(state, folder / 'seed/workspace')
        save(folder / 'capture_v3.json', capture)
        manifest['seed'].update(execution_status='ready', checkpoint_sha256=digest(folder / 'seed/checkpoint.json'),
            capture_sha256=digest(folder / 'capture_v3.json'))
        save(folder / 'manifest.json', manifest)
        expected_files = {name: digest(folder / 'seed/workspace' / name) for name in INPUTS}
        expected_files[NEW_INDEX] = digest(folder / 'seed/workspace' / OLD_INDEX)
        for trial in manifest['trials']:
            active = trial['name']
            target = folder / trial['name']
            fork_run(folder, 'seed', trial['name'])
            workspace = target / 'workspace'
            (workspace / NEW_INDEX).parent.mkdir(parents=True)
            shutil.move(workspace / OLD_INDEX, workspace / NEW_INDEX)
            python = target / 'venv/bin/python'
            venv.EnvBuilder(with_pip=False).create(python.parent.parent)
            if inventory(python) != packages:
                raise ValueError('Trial and seed dependency inventories differ')
            actual_files = {str(p.relative_to(workspace)): digest(p) for p in workspace.rglob('*') if p.is_file()}
            if actual_files != expected_files:
                raise ValueError('Trial input parity failure')
            trial.update(execution_status='prepared', python=str(python), packages_before=packages, initial_sha256=actual_files)
            save(folder / 'manifest.json', manifest)
        for trial in manifest['trials']:
            active = trial['name']
            target, python = folder / trial['name'], Path(trial['python'])
            assert_sources(folder, manifest)
            if inventory(python) != packages or any(digest(target / 'workspace' / p) != value for p, value in trial['initial_sha256'].items()):
                raise ValueError('Trial changed after preparation')
            trial.update(execution_status='running', started_at=timestamp())
            manifest['execution_status'] = 'running'
            save(folder / 'manifest.json', manifest)
            print(f"Starting {trial['name']} ({trial['mode']})", flush=True)
            if trial['mode'].startswith('evidence'):
                client = PolicyClient(config, target / 'resume_api.jsonl', budget)
                EvidenceExperiment(config, folder, client).resume_with_evidence(trial['name'], python, capture, ['.'],
                    'log-summary-v1' if trial['mode'].endswith('_verify') else None)
            else:
                context = (folder / 'seed/workspace', target / 'workspace')
                client = ContentClient(config, target / 'resume_api.jsonl', budget, trial['mode'], context)
                Experiment(config, folder, client).resume(trial['name'], python, 'baseline')
            checks, check_errors = validate(target / 'workspace', folder / 'seed/workspace', NEW_INDEX)
            if not all(checks.values()) or check_errors or inventory(python) != packages:
                raise ValueError('Trial failed independent artifact/inventory validation: ' + repr(checks))
            trial.update(execution_status='finished', ended_at=timestamp())
            manifest['known_returned_tokens'] = budget['used']
            save(folder / 'manifest.json', manifest)
            print(f"Finished {trial['name']}; cumulative returned tokens={budget['used']}", flush=True)
        active = None
        manifest.update(execution_status='finished', known_returned_tokens=budget['used'], soft_limit_exceeded=budget['used'] > token_limit)
        save(folder / 'manifest.json', manifest)
        collect(folder)
    except Exception as error:
        interruption = {'at': timestamp(), 'active': active, 'error_type': type(error).__name__,
            'error': config.redact(str(error)), 'known_returned_tokens': budget['used']}
        manifest.update(execution_status='interrupted', known_returned_tokens=budget['used'])
        if active == 'seed':
            manifest['seed']['execution_status'] = 'failed'
        elif active:
            next(t for t in manifest['trials'] if t['name'] == active)['execution_status'] = 'failed'
        save(folder / 'manifest.json', manifest)
        save(folder / 'interrupted.json', interruption)
        try:
            collect(folder)
        except Exception as audit_error:
            interruption['collection_error'] = config.redact(str(audit_error))
            save(folder / 'interrupted.json', interruption)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'collect'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.local.toml')
    parser.add_argument('--token-limit', type=int, default=250000)
    args = parser.parse_args()
    if args.action == 'run':
        run_study(args.out, args.config, args.token_limit)
    else:
        collect(args.out.resolve())
