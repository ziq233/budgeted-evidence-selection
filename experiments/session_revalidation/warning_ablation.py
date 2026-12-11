"""Paired reminder ablation on a frozen real-model prefix; no retries/fallbacks."""
import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import statistics
import sys

from agentip.config import load_config
from experiments.session_revalidation.core import revalidate
from experiments.session_revalidation.live_pilot import (
    BudgetClient, CONDITIONS, RecordedTools, RESUME, hash_bytes, message_hash,
    run_segment, write_json,
)
from experiments.session_revalidation.research_task import PREAMBLE, SCRIPTS, evaluate


POLICIES = ('none', 'generic', 'closure')
REPLICATES = 2
WINDOW = 4
ORDER_SEED = 101031
GENERIC = ('暂停期间，本地环境可能已经变化。继续前请检查完成当前任务所依赖的输入、'
           '配置和脚本是否仍与历史观察一致。')
IMMUTABLE = ('README.md', 'measurements.json', 'calibration.json', 'analysis_plan.json',
             'methods.txt', 'report_style.txt', *SCRIPTS)


def load(path):
    return json.loads(path.read_text())


def tree_hashes(root):
    return {p.relative_to(root).as_posix(): hash_bytes(p.read_bytes())
            for p in sorted(root.rglob('*')) if p.is_file()}


def validate_seed(source):
    state, summary = load(source / 'seed/state.json'), load(source / 'seed_summary.json')
    if state['status'] != 'paused' or state['messages'][-1]['role'] != 'tool':
        raise ValueError('Source must pause after a complete tool result')
    if message_hash(state['messages']) != summary['messages_sha256']:
        raise ValueError('Source prefix hash mismatch')
    if tree_hashes(source / 'seed/workspace') != summary['workspace_sha256']:
        raise ValueError('Source workspace hash mismatch')
    if hash_bytes((source / 'seed/observations.sqlite3').read_bytes()) != summary['index_sha256']:
        raise ValueError('Source index hash mismatch')
    for name, code in SCRIPTS.items():
        if (source / 'seed/workspace' / name).read_text() != PREAMBLE + code:
            raise ValueError('Source script differs from current frozen fixture')
    return state, summary


def resume_messages(prefix, workspace, index, policy):
    if policy not in POLICIES:
        raise ValueError('Unknown ablation policy')
    check = revalidate(workspace, index, 'closure', WINDOW) if policy == 'closure' else None
    extra = GENERIC if policy == 'generic' else check['notice'] if check else ''
    messages = copy.deepcopy(prefix)
    messages.append({'role': 'user', 'content': RESUME + ('\n' + extra if extra else '')})
    return messages, check


def trial_name(condition, policy, replicate):
    return f'{condition}__{policy}__r{replicate}'


def make_protocol(source, client, summary):
    ordering = [(c, p, r) for r in range(1, REPLICATES + 1) for c in CONDITIONS for p in POLICIES]
    random.Random(ORDER_SEED).shuffle(ordering)
    return {
        'question': 'Does a general environment-change reminder match concrete static evidence?',
        'source_run': str(source), 'prefix_sha256': summary['messages_sha256'],
        'source_preparation_usage': summary['usage'],
        'source_preparation_charged_again': False,
        'source_recording_bytes': summary['recording_bytes'],
        'base_url': client.config.base_url, 'model': client.config.model,
        'enable_thinking': False, 'temperature': 0, 'max_response_tokens': 1600,
        'window': WINDOW, 'replicates': REPLICATES, 'policies': POLICIES,
        'conditions': CONDITIONS, 'order': ordering, 'order_seed': ORDER_SEED,
        'generic_notice': GENERIC, 'neutral_resume': RESUME,
        'resume_max_rounds': 24, 'budget_guard': client.budget,
        'primary_metrics': ['independent final-output correctness',
                            'all provider-reported resume input and output tokens'],
        'secondary_metrics': ['model requests', 'tool actions', 'files checked', 'local bytes read'],
        'comparison': 'All arms rerun on the same Token Plan; old endpoint outcomes are not controls',
        'interpretation': 'One frozen prefix, two repeat invocations; not independent tasks',
        'failure_policy': 'Persist the failure and halt the batch; no retry or provider switching',
        'code_sha256': {p.name: hash_bytes(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')},
    }


def run(source, root, budget):
    state, summary = validate_seed(source)
    original = tree_hashes(source / 'seed')
    root.mkdir(parents=True, exist_ok=False)
    client = BudgetClient(root, budget)
    if client.config.model != load(source / 'protocol.json')['model']:
        raise ValueError('Ablation requires the same named model as the source prefix')
    protocol = make_protocol(source, client, summary)
    write_json(root / 'protocol.json', protocol)  # Saved before the first model request.
    shutil.copytree(source / 'seed', root / 'seed')
    write_json(root / 'seed_summary.json', summary)
    write_json(root / 'source_seed_sha256.json', original)
    prefix = state['messages']
    script_hashes = {s: summary['workspace_sha256'][s] for s in SCRIPTS}
    rows = []
    active = None
    try:
        for condition, policy, replicate in protocol['order']:
            active = trial_name(condition, policy, replicate)
            trial = root / active
            trial.mkdir()
            workspace = trial / 'workspace'
            shutil.copytree(root / 'seed/workspace', workspace)
            if condition == 'calibration_changed':
                data = load(workspace / 'calibration.json')
                data['scale'] = 2.0
                (workspace / 'calibration.json').write_text(json.dumps(data))
            initial_hashes = tree_hashes(workspace)
            write_json(trial / 'initial_workspace_sha256.json', initial_hashes)
            messages, check = resume_messages(prefix, workspace, root / 'seed/observations.sqlite3', policy)
            if message_hash(messages[:-1]) != summary['messages_sha256']:
                raise AssertionError('Source prefix altered')
            write_json(trial / 'initial_messages.json', messages)
            write_json(trial / 'check.json', check)
            finished = run_segment(trial, messages,
                                   RecordedTools(workspace, script_hashes,
                                                 starting_seq=len(state['tool_calls'])),
                                   client, protocol['resume_max_rounds'])
            evaluation = evaluate(workspace)
            write_json(trial / 'evaluation.json', evaluation)
            if any(hash_bytes((workspace / p).read_bytes()) != initial_hashes[p] for p in IMMUTABLE):
                raise AssertionError('Model changed an immutable input')
            actions = [{'name': call['function']['name'],
                        'path': json.loads(call['function']['arguments'])['path']}
                       for call in finished['tool_calls']]
            row = {'trial': active, 'condition': condition, 'policy': policy, 'replicate': replicate,
                   'correct': evaluation['correct'], 'status': finished['status'],
                   'usage': finished['usage'], 'model_calls': finished['model_calls'],
                   'tool_calls': len(actions), 'actions': actions,
                   'checked_files': check['checked_files'] if check else 0,
                   'checker_read_bytes': check['read_bytes'] if check else 0,
                   'checker_elapsed_ms': check['elapsed_ms'] if check else 0,
                   'notice_chars': len(messages[-1]['content']) - len(RESUME)}
            rows.append(row)
            write_json(root / 'results.json', rows)
            print(json.dumps({'trial_complete': active, 'correct': row['correct'],
                              'resume_tokens': row['usage']['total_tokens']}), flush=True)
        if tree_hashes(source / 'seed') != original or tree_hashes(root / 'seed') != original:
            raise AssertionError('Frozen seed changed')
        write_json(root / 'completion.json', {'status': 'completed', 'trials': len(rows),
                   'requests': client.calls, 'resume_tokens': client.used,
                   'source_and_copy_preserved': True})
    except Exception as error:
        write_json(root / 'failure.json', {'trial': active, 'completed_trials': len(rows),
                   'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
                   'attempted_requests': client.calls, 'reported_tokens': client.used})
        raise


def analyze(root):
    protocol, completion = load(root / 'protocol.json'), load(root / 'completion.json')
    rows, seed = load(root / 'results.json'), load(root / 'seed/state.json')
    expected_trials = {trial_name(*entry) for entry in protocol['order']}
    assert {r['trial'] for r in rows} == expected_trials
    assert len(rows) == len(expected_trials) == completion['trials']
    assert tree_hashes(root / 'seed') == load(root / 'source_seed_sha256.json')
    assert message_hash(seed['messages']) == protocol['prefix_sha256']
    initial_by_condition, ledger, grouped = {}, [], []
    tokens = requests = cached = 0
    for row in rows:
        folder = root / row['trial']
        state = load(folder / 'state.json')
        initial = load(folder / 'initial_messages.json')
        assert initial[:-1] == seed['messages']
        assert state['messages'][:len(initial)] == initial
        check = load(folder / 'check.json')
        extra = (protocol['generic_notice'] if row['policy'] == 'generic'
                 else check['notice'] if row['policy'] == 'closure' else '')
        assert initial[-1]['content'] == protocol['neutral_resume'] + ('\n' + extra if extra else '')
        assert (check is None) == (row['policy'] != 'closure')
        response_log = [json.loads(x) for x in (folder / 'responses.jsonl').read_text().splitlines()]
        request_log = [json.loads(x) for x in (folder / 'requests.jsonl').read_text().splitlines()]
        tally = {k: sum(x['response']['usage'][k] for x in response_log) for k in row['usage']}
        assert tally == row['usage'] == state['usage']
        assert len(response_log) == len(request_log) == row['model_calls'] == state['model_calls']
        assert state['status'] == row['status'] == 'finished'
        # Each call is paired with the exact model-visible message prefix.
        cursor = len(initial)
        for request, response in zip(request_log, response_log):
            assert request['message_count'] == cursor
            assert request['messages_sha256'] == message_hash(state['messages'][:cursor])
            message = response['response']['choices'][0]['message']
            assert message == state['messages'][cursor]
            cursor += 1 + len(message.get('tool_calls') or [])
        assert cursor == len(state['messages'])
        calls = [m['tool_calls'][0] for m in state['messages'][len(initial):]
                 if m['role'] == 'assistant' and m.get('tool_calls')]
        assert calls == state['tool_calls']
        actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']}
                   for c in calls]
        assert actions == row['actions'] and len(actions) == row['tool_calls']
        workspace_hashes = load(folder / 'initial_workspace_sha256.json')
        condition = row['condition']
        if condition in initial_by_condition:
            assert workspace_hashes == initial_by_condition[condition]
        initial_by_condition[condition] = workspace_hashes
        for name in IMMUTABLE:
            assert hash_bytes((folder / 'workspace' / name).read_bytes()) == workspace_hashes[name]
        evaluation = evaluate(folder / 'workspace')
        assert evaluation == load(folder / 'evaluation.json') and row['correct'] == evaluation['correct']
        cached_here = sum(x['response']['usage'].get('prompt_tokens_details', {}).get('cached_tokens', 0)
                          for x in response_log)
        tokens += tally['total_tokens']
        requests += len(response_log)
        cached += cached_here
        ledger.append({'trial': row['trial'], **tally, 'cached_prompt_tokens': cached_here})
    differences = sorted(p for p, v in initial_by_condition['unchanged'].items()
                         if initial_by_condition['calibration_changed'][p] != v)
    assert differences == ['calibration.json']
    assert tokens == completion['resume_tokens'] == load(root / 'usage.json')['total_tokens']
    assert requests == completion['requests'] == load(root / 'usage.json')['requests']
    for condition in protocol['conditions']:
        for policy in protocol['policies']:
            group = [r for r in rows if r['condition'] == condition and r['policy'] == policy]
            assert len(group) == protocol['replicates']
            grouped.append({'condition': condition, 'policy': policy, 'n': len(group),
                            'correct': sum(r['correct'] for r in group),
                            'tokens': [r['usage']['total_tokens'] for r in group],
                            'mean_tokens': statistics.mean(r['usage']['total_tokens'] for r in group),
                            'model_calls': [r['model_calls'] for r in group],
                            'tool_calls': [r['tool_calls'] for r in group]})
    paired = []
    for condition in protocol['conditions']:
        for replicate in range(1, protocol['replicates'] + 1):
            by_policy = {r['policy']: r for r in rows if r['condition'] == condition
                         and r['replicate'] == replicate}
            g, c = by_policy['generic'], by_policy['closure']
            both = g['correct'] and c['correct']
            paired.append({'condition': condition, 'replicate': replicate,
                           'both_correct': both,
                           'closure_minus_generic_tokens': c['usage']['total_tokens'] - g['usage']['total_tokens'],
                           'saving_fraction_if_both_correct':
                           1 - c['usage']['total_tokens'] / g['usage']['total_tokens'] if both else None})
    return {'status': 'audit_passed', 'trials': len(rows), 'requests': requests,
            'resume_tokens': tokens, 'cached_prompt_tokens_included_in_total': cached,
            'source_preparation_tokens_not_charged_again': protocol['source_preparation_usage']['total_tokens'],
            'same_prefix': True, 'same_initial_workspace_per_condition': True,
            'source_copy_preserved': True, 'only_mutated_input': differences,
            'groups': grouped, 'paired_generic_vs_closure': paired, 'ledger': ledger,
            'limitations': ['one synthetic research workflow and one frozen real-model prefix',
                            'two repeat invocations are not two independent tasks',
                            'temperature zero does not guarantee deterministic service output',
                            'old full-scan outcomes are not a same-endpoint control',
                            'no confidence interval or generalized savings claim']}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--source', type=Path, required=True)
    run_parser.add_argument('--output', type=Path, required=True)
    run_parser.add_argument('--budget', type=int, default=400_000)
    audit_parser = sub.add_parser('audit')
    audit_parser.add_argument('root', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'run':
            if args.budget <= 0:
                raise ValueError('Budget must be positive')
            run(args.source.resolve(), args.output.resolve(), args.budget)
        else:
            audit = analyze(args.root.resolve())
            if (args.root / 'audit.json').exists():
                raise FileExistsError('Audit report already exists')
            write_json(args.root / 'audit.json', audit)
            print(json.dumps(audit, ensure_ascii=False, indent=2))
    except Exception as error:
        print(json.dumps({'error_type': type(error).__name__,
                          'detail': load_config().redact(str(error))}), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
