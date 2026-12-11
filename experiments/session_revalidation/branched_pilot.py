"""Frozen-detector transfer to a longer, branched research workflow."""
import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import sqlite3

from agentip.config import load_config
from experiments.session_revalidation.branched_task import (
    SCRIPTS, TASK, archive_hashes, create_workspace, evaluate, expected, validate_archive,
)
from experiments.session_revalidation.core import Recorder, revalidate
from experiments.session_revalidation.live_pilot import (
    BudgetClient, RecordedTools, RESUME, SYSTEM, hash_bytes, message_hash, write_json,
)
from experiments.session_revalidation.refresh_controls import SHARED
from experiments.session_revalidation.warning_ablation import load, tree_hashes

POLICIES = ('all', 'tail', 'closure')
CONDITIONS = ('unchanged', 'main_a_changed', 'archive_changed')
WINDOW = 8


def segment(folder, messages, executor, client, rounds, pause_script=None):
    state = {'status': 'running', 'messages': copy.deepcopy(messages), 'tool_calls': [],
             'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}, 'model_calls': 0}
    write_json(folder / 'state.json', state)
    try:
        for _ in range(rounds):
            message, usage = client.complete(state['messages'], folder)
            state['model_calls'] += 1
            for k in state['usage']:
                state['usage'][k] += usage[k]
            state['messages'].append(message)
            calls = message.get('tool_calls') or []
            if not calls:
                state['status'] = 'finished'
                break
            if len(calls) != 1:
                raise ValueError('Exactly one tool call per response required')
            call = calls[0]
            state['tool_calls'].append(call)
            write_json(folder / 'state.json', state)
            result = executor.execute(call)
            state['messages'].append({'role': 'tool', 'tool_call_id': call['id'],
                                      'content': json.dumps(result, ensure_ascii=False)})
            write_json(folder / 'state.json', state)
            if pause_script and call['function']['name'] == 'run_python' and json.loads(
                    call['function']['arguments'])['path'] == pause_script:
                state['status'] = 'paused'
                break
        else:
            raise RuntimeError('Round limit reached')
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=client.config.redact(str(error)))
        raise
    finally:
        write_json(folder / 'state.json', state)
    return state


def mutate(workspace, condition):
    if condition == 'unchanged':
        return
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition')
    path = workspace / ('a_calibration.json' if condition == 'main_a_changed' else 'reference_calibration.json')
    data = load(path)
    data['scale'] *= 2
    path.write_text(json.dumps(data))


def run(root, budget):
    root.mkdir(parents=True, exist_ok=False)
    client = BudgetClient(root, budget)
    ordering = [(c, p) for c in CONDITIONS for p in POLICIES]
    random.Random(101051).shuffle(ordering)
    protocol = {'model': client.config.model, 'base_url': client.config.base_url,
                'enable_thinking': False, 'temperature': 0, 'max_response_tokens': 1600,
                'conditions': CONDITIONS, 'policies': POLICIES, 'replicates': 1, 'window': WINDOW,
                'order_seed': 101051, 'order': ordering, 'budget_guard': budget,
                'preparation_max_rounds': 80, 'resume_max_rounds': 32,
                'pause': 'first successful 90_draft.py complete tool result',
                'neutral_resume': RESUME, 'shared_instruction': SHARED,
                'scope_diagnostic_windows': [8, 16, 32],
                'primary_metrics': ['independent current main-report correctness and archive preservation',
                                    'all resume input/output tokens'],
                'no_history_padding_or_minimum_steps': True,
                'failure_policy': 'halt and persist error; no retries, fallback or selective removal',
                'data': 'new synthetic three-assay workflow plus a historical reference-QC archive',
                'code_sha256': {p.name: hash_bytes(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')}}
    write_json(root / 'protocol.json', protocol)
    seed = root / 'seed'; seed.mkdir()
    immutable = create_workspace(seed / 'workspace')
    inputs = tree_hashes(seed / 'workspace')
    scripts = {name: inputs[name] for name in SCRIPTS}
    rows, active = [], 'seed'
    try:
        recorder = Recorder(seed / 'workspace', seed / 'observations.sqlite3')
        try:
            state = segment(seed, [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': TASK}],
                            RecordedTools(seed / 'workspace', scripts, recorder), client, 80, '90_draft.py')
            recording_bytes = recorder.capture_bytes
        finally:
            recorder.close()
        if state['status'] != 'paused':
            raise RuntimeError('Model finished before the fixed pause point')
        validate_archive(seed / 'workspace')
        if load(seed / 'workspace/main_draft.json')['result'] != expected(seed / 'workspace'):
            raise ValueError('Prepared draft is incorrect before any environmental change')
        assert all(hash_bytes((seed / 'workspace' / p).read_bytes()) == inputs[p] for p in immutable)
        archived = archive_hashes(seed / 'workspace')
        saved = tree_hashes(seed)
        summary = {'messages_sha256': message_hash(state['messages']), 'tool_calls': len(state['tool_calls']),
                   'model_calls': state['model_calls'], 'usage': state['usage'], 'recording_bytes': recording_bytes,
                   'index_bytes': (seed / 'observations.sqlite3').stat().st_size,
                   'index_sha256': hash_bytes((seed / 'observations.sqlite3').read_bytes()),
                   'workspace_sha256': tree_hashes(seed / 'workspace'),
                   'immutable_inputs': immutable, 'archive_sha256': archived, 'seed_tree_sha256': saved}
        write_json(root / 'seed_summary.json', summary)
        diagnostics = []
        for condition in CONDITIONS:
            workspace = root / 'initial_conditions' / condition
            shutil.copytree(seed / 'workspace', workspace)
            mutate(workspace, condition)
            before = tree_hashes(workspace)
            for policy, window in [('all', WINDOW), *[(p, w) for p in ('tail', 'closure') for w in (8, 16, 32)]]:
                check = revalidate(workspace, seed / 'observations.sqlite3', policy, window)
                diagnostics.append({'condition': condition, **check})
            assert tree_hashes(workspace) == before
        write_json(root / 'scope_diagnostics.json', diagnostics)
        for condition, policy in ordering:
            active = condition + '__' + policy
            trial = root / active; trial.mkdir()
            workspace = trial / 'workspace'
            shutil.copytree(root / 'initial_conditions' / condition, workspace)
            initial = tree_hashes(workspace)
            write_json(trial / 'initial_workspace_sha256.json', initial)
            check = revalidate(workspace, seed / 'observations.sqlite3', policy, WINDOW)
            assert tree_hashes(workspace) == initial
            write_json(trial / 'check.json', check)
            messages = copy.deepcopy(state['messages']) + [{'role': 'user', 'content': RESUME + '\n' + SHARED + '\n' + check['notice']}]
            write_json(trial / 'initial_messages.json', messages)
            finished = segment(trial, messages, RecordedTools(workspace, scripts, starting_seq=len(state['tool_calls'])), client, 32)
            evaluation = evaluate(workspace, archived)
            write_json(trial / 'evaluation.json', evaluation)
            assert all(hash_bytes((workspace / p).read_bytes()) == initial[p] for p in immutable)
            actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']}
                       for c in finished['tool_calls']]
            row = {'trial': active, 'condition': condition, 'policy': policy, 'status': finished['status'],
                   'correct': evaluation['correct'], 'archive_preserved': evaluation['archive_preserved'],
                   'usage': finished['usage'], 'model_calls': finished['model_calls'], 'tool_calls': len(actions),
                   'actions': actions, 'reference_actions': [a for a in actions if a['path'].startswith('reference_') or a['path']=='sealed_reference.json'],
                   'checked_files': check['checked_files'], 'checker_read_bytes': check['read_bytes'],
                   'checker_elapsed_ms': check['elapsed_ms'], 'changed_paths': check['changed_paths']}
            rows.append(row)
            write_json(root / 'results.json', rows)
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
    protocol, completion, summary = load(root/'protocol.json'), load(root/'completion.json'), load(root/'seed_summary.json')
    rows, seed = load(root/'results.json'), load(root/'seed/state.json')
    assert tree_hashes(root/'seed') == summary['seed_tree_sha256']
    assert message_hash(seed['messages']) == summary['messages_sha256']
    assert len(rows) == completion['trials'] == len(protocol['order'])
    assert {r['trial'] for r in rows} == {c+'__'+p for c,p in protocol['order']}
    ledger, request_ids, initial_by_condition = [], [], {}
    for folder in [root/'seed', *[root/r['trial'] for r in rows]]:
        state = load(folder/'state.json')
        responses = [json.loads(s) for s in (folder/'responses.jsonl').read_text().splitlines()]
        requests = [json.loads(s) for s in (folder/'requests.jsonl').read_text().splitlines()]
        tally = {k:sum(r['response']['usage'][k] for r in responses) for k in state['usage']}
        assert tally == state['usage']
        assert len(requests) == len(responses) == state['model_calls']
        initial = state['messages'][:2] if folder.name=='seed' else load(folder/'initial_messages.json')
        cursor = len(initial)
        for req, res in zip(requests, responses):
            u = res['response']['usage']; assert u['prompt_tokens'] + u['completion_tokens'] == u['total_tokens']
            assert req['message_count'] == cursor and req['messages_sha256'] == message_hash(state['messages'][:cursor])
            message = res['response']['choices'][0]['message']; assert message == state['messages'][cursor]
            cursor += 1 + len(message.get('tool_calls') or [])
            request_ids.append(req['request_number'])
        assert cursor == len(state['messages'])
        calls = [c for m in state['messages'][len(initial):] if m['role']=='assistant' for c in m.get('tool_calls',[])]
        assert calls == state['tool_calls']
        cached = sum(r['response']['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0) for r in responses)
        ledger.append({'segment':folder.name, **tally,'cached_prompt_tokens':cached,'requests':len(requests)})
        if folder.name=='seed':
            assert state['status']=='paused'
            continue
        row = next(r for r in rows if r['trial']==folder.name)
        assert state['status']==row['status']=='finished' and tally==row['usage']
        assert state['model_calls']==row['model_calls'] and len(calls)==row['tool_calls']
        assert initial[:-1]==seed['messages'] and state['messages'][:len(initial)]==initial
        check = load(folder/'check.json')
        assert initial[-1]['content']==protocol['neutral_resume']+'\n'+protocol['shared_instruction']+'\n'+check['notice']
        actions=[{'name':c['function']['name'],'path':json.loads(c['function']['arguments'])['path']} for c in calls]
        assert actions==row['actions']
        hashes = load(folder/'initial_workspace_sha256.json')
        assert hashes == tree_hashes(root/'initial_conditions'/row['condition'])
        initial_by_condition[row['condition']]=hashes
        assert all(hash_bytes((folder/'workspace'/p).read_bytes())==hashes[p] for p in summary['immutable_inputs'])
        evaluation = evaluate(folder/'workspace', summary['archive_sha256'])
        assert evaluation==load(folder/'evaluation.json') and evaluation['correct']==row['correct']
        repeated = revalidate(root/'initial_conditions'/row['condition'], root/'seed/observations.sqlite3', row['policy'], protocol['window'])
        assert {k:v for k,v in check.items() if k!='elapsed_ms'}=={k:v for k,v in repeated.items() if k!='elapsed_ms'}
    n=sum(x['requests'] for x in ledger); total=sum(x['total_tokens'] for x in ledger)
    assert sorted(request_ids)==list(range(1,n+1))
    assert n==completion['requests']==load(root/'usage.json')['requests']
    assert total==completion['total_tokens_including_preparation']==load(root/'usage.json')['total_tokens']
    diffs={c:sorted(p for p,h in hashes.items() if initial_by_condition['unchanged'][p]!=h)
           for c,hashes in initial_by_condition.items()}
    assert diffs=={'unchanged':[],'main_a_changed':['a_calibration.json'],'archive_changed':['reference_calibration.json']}
    db=sqlite3.connect((root/'seed/observations.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    try: ids=[r[0] for r in db.execute('SELECT seq FROM events ORDER BY seq')]
    finally: db.close()
    assert ids==[json.loads(m['content'])['observation_id'] for m in seed['messages'] if m['role']=='tool']
    pairs=[]
    for condition in CONDITIONS:
        g={r['policy']:r for r in rows if r['condition']==condition}
        b,c=g['all'],g['closure']; both=b['correct'] and c['correct']
        pairs.append({'condition':condition,'both_correct':both,'closure_minus_all_tokens':c['usage']['total_tokens']-b['usage']['total_tokens'],
                      'saving_fraction_if_both_correct':1-c['usage']['total_tokens']/b['usage']['total_tokens'] if both else None})
    return {'status':'audit_passed','trials':len(rows),'correct_trials':sum(r['correct'] for r in rows),
            'seed_tool_calls':len(ids),'requests':n,'total_tokens_including_preparation':total,
            'preparation_tokens':ledger[0]['total_tokens'],'resume_tokens':total-ledger[0]['total_tokens'],
            'cached_prompt_tokens_included_in_total':sum(x['cached_prompt_tokens'] for x in ledger),
            'same_prefix':True,'same_initial_environment_per_condition':True,'seed_preserved':True,
            'mutated_files':diffs,'paired_all_vs_closure':pairs,'ledger':ledger,
            'limitations':['one new synthetic workflow and one prefix; one trial per cell',
                           'task explicitly defines an archive as historical and sealed',
                           'same restricted Python static candidate subset and fixed scripts',
                           'not an empirical month-long deployment or cross-task success rate']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--budget',type=int,default=1_000_000);args=parser.parse_args()
    try:
        if args.budget<=0:raise ValueError('Budget must be positive')
        run(args.output.resolve(),args.budget)
        write_json(args.output/'audit.json',audit(args.output.resolve()))
    except Exception as error:
        print(json.dumps({'error_type':type(error).__name__,'detail':load_config().redact(str(error))}),flush=True)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
