"""Paired model continuation at a preregistered file budget and branch order.

Preparation is performed by the model, never synthesized from scripted traces.
The old detector, task arithmetic, API client, and earlier results stay frozen.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import shutil

from experiments.session_revalidation.branched_pilot import mutate, segment
from experiments.session_revalidation.branched_task import archive_hashes, evaluate, expected, validate_archive
from experiments.session_revalidation.budget_selection import revalidate_budget
from experiments.session_revalidation.core import Recorder
from experiments.session_revalidation.layout_benchmark import create_layout_workspace
from experiments.session_revalidation.live_pilot import BudgetClient, RecordedTools, RESUME, SYSTEM, hash_bytes, message_hash, write_json
from experiments.session_revalidation.refresh_controls import SHARED
from experiments.session_revalidation.warning_ablation import load, tree_hashes

LAYOUT = 'archive_middle'
WINDOW = 8
CONDITIONS = ('unchanged', 'main_a_changed', 'archive_changed')
ARMS = {'tail_budget': 37, 'recent_files': 37, 'closure': 37, 'all': 50}


def detect(workspace, index, policy):
    return revalidate_budget(workspace, index, policy, ARMS[policy], WINDOW)


def without_timing(check):
    return {k: v for k, v in check.items() if k != 'elapsed_ms'}


def run(root, budget):
    root.mkdir(parents=True, exist_ok=False)
    client = BudgetClient(root, budget)
    order = [(condition, policy) for condition in CONDITIONS for policy in ARMS]
    random.Random(101061).shuffle(order)
    protocol = {
        'model': client.config.model, 'base_url': client.config.base_url,
        'temperature': 0, 'enable_thinking': False, 'max_response_tokens': 1600,
        'layout': LAYOUT, 'window': WINDOW, 'arms_file_limits': ARMS,
        'same_budget_comparison': ['tail_budget', 'recent_files', 'closure'],
        'all_is_larger_budget_reference': True,
        'budget_rationale': '37 is the previous branched pilot closure size, fixed before this layout is run; it is not a general optimum.',
        'conditions': CONDITIONS, 'replicates': 1, 'order_seed': 101061, 'order': order,
        'preparation_max_rounds': 80, 'resume_max_rounds': 32, 'budget_guard': budget,
        'neutral_resume': RESUME, 'shared_instruction': SHARED,
        'pause': 'first successful 90_draft.py complete tool result',
        'no_history_padding_or_minimum_steps': True,
        'data': 'synthetic three-assay task; reference archive scheduled between A and B',
        'failure_policy': 'halt and retain failures; no retry, provider switching, truncation, or replacement arm',
        'scope_cost': 'unique checked files; actual bytes and metadata work separately reported, not byte matched',
        'primary_metrics': ['independently verified current main-report correctness plus archive preservation', 'all resume tokens and request counts'],
        'code_sha256': {str(p): hash_bytes(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')},
    }
    write_json(root / 'protocol.json', protocol)
    rows, active = [], 'seed'
    try:
        seed = root / 'seed'; seed.mkdir()
        fixture = create_layout_workspace(seed / 'workspace', LAYOUT)
        scripts, immutable = fixture['script_hashes'], fixture['immutable_inputs']
        initial_inputs = tree_hashes(seed / 'workspace')
        recorder = Recorder(seed / 'workspace', seed / 'observations.sqlite3')
        try:
            state = segment(seed, [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': fixture['task']}],
                            RecordedTools(seed / 'workspace', scripts, recorder), client, 80, '90_draft.py')
            recording_bytes = recorder.capture_bytes
        finally:
            recorder.close()
        if state['status'] != 'paused':
            raise RuntimeError('Model finished before the fixed pause point')
        validate_archive(seed / 'workspace')
        if load(seed / 'workspace/main_draft.json')['result'] != expected(seed / 'workspace'):
            raise ValueError('Draft incorrect before mutation')
        assert all(hash_bytes((seed / 'workspace' / p).read_bytes()) == initial_inputs[p] for p in immutable)
        archived = archive_hashes(seed / 'workspace')
        saved = tree_hashes(seed)
        summary = {'messages_sha256': message_hash(state['messages']), 'tool_calls': len(state['tool_calls']),
                   'model_calls': state['model_calls'], 'usage': state['usage'], 'recording_bytes': recording_bytes,
                   'index_bytes': (seed / 'observations.sqlite3').stat().st_size, 'seed_tree_sha256': saved,
                   'immutable_inputs': immutable, 'script_hashes': scripts, 'archive_sha256': archived}
        write_json(root / 'seed_summary.json', summary)
        # Scope selection has no access to mutation labels or task correctness.
        # Validate every predeclared arm before any model continuation.
        scopes = {}
        for condition in CONDITIONS:
            workspace = root / 'initial_conditions' / condition
            shutil.copytree(seed / 'workspace', workspace)
            mutate(workspace, condition)
            before = tree_hashes(workspace)
            for policy in ARMS:
                scopes[condition + '__' + policy] = detect(workspace, seed / 'observations.sqlite3', policy)
            assert tree_hashes(workspace) == before
        write_json(root / 'pre_resume_scopes.json', scopes)
        for condition, policy in order:
            active = condition + '__' + policy
            trial = root / active; trial.mkdir()
            workspace = trial / 'workspace'
            shutil.copytree(root / 'initial_conditions' / condition, workspace)
            initial = tree_hashes(workspace)
            write_json(trial / 'initial_workspace_sha256.json', initial)
            check = detect(workspace, seed / 'observations.sqlite3', policy)
            assert without_timing(check) == without_timing(scopes[active])
            assert tree_hashes(workspace) == initial
            write_json(trial / 'check.json', check)
            messages = copy.deepcopy(state['messages']) + [{'role': 'user', 'content': RESUME + '\n' + SHARED + '\n' + check['notice']}]
            write_json(trial / 'initial_messages.json', messages)
            finished = segment(trial, messages, RecordedTools(workspace, scripts, starting_seq=len(state['tool_calls'])), client, 32)
            evaluation = evaluate(workspace, archived)
            write_json(trial / 'evaluation.json', evaluation)
            assert all(hash_bytes((workspace / p).read_bytes()) == initial[p] for p in immutable)
            actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']} for c in finished['tool_calls']]
            row = {'trial': active, 'condition': condition, 'policy': policy, 'file_budget': ARMS[policy],
                   'correct': evaluation['correct'], 'archive_preserved': evaluation['archive_preserved'],
                   'status': finished['status'], 'usage': finished['usage'], 'model_calls': finished['model_calls'],
                   'tool_calls': len(actions), 'actions': actions, 'checked_files': check['checked_files'],
                   'checker_read_bytes': check['read_bytes'], 'checker_elapsed_ms': check['elapsed_ms'],
                   'changed_paths': check['changed_paths'], 'selection_metadata': check['selection_metadata']}
            rows.append(row); write_json(root / 'results.json', rows)
            print(json.dumps({'trial_complete': active, 'correct': row['correct'], 'resume_tokens': row['usage']['total_tokens']}), flush=True)
        assert tree_hashes(seed) == saved
        write_json(root / 'completion.json', {'status': 'completed', 'trials': len(rows), 'requests': client.calls,
                   'total_tokens_including_preparation': client.used, 'seed_preserved': True})
    except Exception as error:
        write_json(root / 'failure.json', {'active': active, 'completed_trials': len(rows),
                   'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
                   'requests': client.calls, 'reported_tokens': client.used})
        raise


def audit(root):
    """Independently reconcile raw requests, responses, scopes, and task outputs."""
    protocol, summary, completion = [load(root / p) for p in ('protocol.json', 'seed_summary.json', 'completion.json')]
    rows, seed = load(root / 'results.json'), load(root / 'seed/state.json')
    assert tree_hashes(root / 'seed') == summary['seed_tree_sha256']
    assert message_hash(seed['messages']) == summary['messages_sha256']
    assert protocol['arms_file_limits'] == ARMS
    assert len(rows) == len(protocol['order']) == completion['trials']
    assert {r['trial'] for r in rows} == {c + '__' + p for c, p in protocol['order']}
    ledger, request_ids = [], []
    for folder in [root / 'seed', *[root / r['trial'] for r in rows]]:
        state = load(folder / 'state.json')
        responses = [json.loads(s) for s in (folder / 'responses.jsonl').read_text().splitlines()]
        requests = [json.loads(s) for s in (folder / 'requests.jsonl').read_text().splitlines()]
        tally = {k: sum(r['response']['usage'][k] for r in responses) for k in state['usage']}
        assert tally == state['usage']
        assert len(responses) == len(requests) == state['model_calls']
        initial = state['messages'][:2] if folder.name == 'seed' else load(folder / 'initial_messages.json')
        cursor = len(initial)
        for req, res in zip(requests, responses):
            usage = res['response']['usage']
            assert usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens']
            assert req['message_count'] == cursor and req['messages_sha256'] == message_hash(state['messages'][:cursor])
            msg = res['response']['choices'][0]['message']
            assert msg == state['messages'][cursor]
            cursor += 1 + len(msg.get('tool_calls') or [])
            request_ids.append(req['request_number'])
        assert cursor == len(state['messages'])
        calls = [c for m in state['messages'][len(initial):] if m['role'] == 'assistant' for c in m.get('tool_calls', [])]
        assert calls == state['tool_calls']
        ledger.append({'segment': folder.name, **tally, 'requests': len(requests),
                       'cached_prompt_tokens': sum(r['response']['usage'].get('prompt_tokens_details', {}).get('cached_tokens', 0) for r in responses)})
        if folder.name == 'seed':
            assert state['status'] == 'paused'
            continue
        row = next(r for r in rows if r['trial'] == folder.name)
        assert state['status'] == row['status'] == 'finished' and tally == row['usage']
        assert len(calls) == row['tool_calls'] and len(requests) == row['model_calls']
        assert initial[:-1] == seed['messages'] and state['messages'][:len(initial)] == initial
        check = load(folder / 'check.json')
        assert initial[-1]['content'] == protocol['neutral_resume'] + '\n' + protocol['shared_instruction'] + '\n' + check['notice']
        assert check['checked_files'] <= ARMS[row['policy']] == row['file_budget']
        repeated = detect(root / 'initial_conditions' / row['condition'], root / 'seed/observations.sqlite3', row['policy'])
        assert without_timing(repeated) == without_timing(check)
        assert check['checked_files'] == row['checked_files'] and check['read_bytes'] == row['checker_read_bytes']
        assert check['changed_paths'] == row['changed_paths'] and check['selection_metadata'] == row['selection_metadata']
        hashes = load(folder / 'initial_workspace_sha256.json')
        assert hashes == tree_hashes(root / 'initial_conditions' / row['condition'])
        assert all(hash_bytes((folder / 'workspace' / p).read_bytes()) == hashes[p] for p in summary['immutable_inputs'])
        actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']} for c in calls]
        assert row['actions'] == actions
        evaluation = evaluate(folder / 'workspace', summary['archive_sha256'])
        assert evaluation == load(folder / 'evaluation.json') and evaluation['correct'] == row['correct']
    n, total = sum(x['requests'] for x in ledger), sum(x['total_tokens'] for x in ledger)
    assert sorted(request_ids) == list(range(1, n + 1))
    assert n == completion['requests'] == load(root / 'usage.json')['requests']
    assert total == completion['total_tokens_including_preparation'] == load(root / 'usage.json')['total_tokens']
    result = {'status': 'passed', 'trials': len(rows), 'correct_trials': sum(r['correct'] for r in rows),
              'seed_tool_calls': summary['tool_calls'], 'requests': n, 'total_tokens_including_preparation': total,
              'cached_prompt_tokens_included_in_total': sum(x['cached_prompt_tokens'] for x in ledger), 'ledger': ledger}
    write_json(root / 'audit.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=750_000)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if not args.audit_only:
        run(args.output, args.budget)
    print(json.dumps(audit(args.output), ensure_ascii=False, indent=2))
