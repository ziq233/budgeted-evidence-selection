"""Frozen three-arm screen of sequential, batched and proactive recovery.

Full historical messages are retained. Proactive values come from registered
producer execution, never from the scoring oracle. This is not a sandbox.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import time
from urllib.error import HTTPError
from urllib.request import Request

from agentip.config import load_config
from agentip.model import assistant_message
from experiments.session_revalidation.evidence_pilot import strict_usage
from experiments.session_revalidation import observed_live_pilot as old
from experiments.session_revalidation import observed_live_task as task
from experiments.session_revalidation import observed_resume
from experiments.session_revalidation import resume_execution_plan as recovery

ROOT = old.ROOT
CASES = old.CASES
POLICIES = ('sequential', 'batch', 'proactive')
MAX_BUDGET = 200_000
ORDER_SEED = 101125
GUIDANCE = ('Current results supplied by the runtime may be reused without rereading '
            'only for confirmation. A recovery plan, when available, runs registered '
            'read-only producers for its selected goal using the recorded dependencies. '
            'You still need to publish the current report and return its JSON.')
CODE_FILES = old.CODE_FILES + (
    'experiments/session_revalidation/resume_execution_plan.py',
    'experiments/session_revalidation/test_resume_execution_plan.py',
    'experiments/session_revalidation/resume_execution_pilot.py',
    'experiments/session_revalidation/test_resume_execution_pilot.py',
)
canonical, digest, load, dump, append, tree = old.canonical, old.digest, old.load, old.dump, old.append, old.tree


def code_hashes():
    return {name: digest((ROOT / name).read_bytes()) for name in CODE_FILES}


def ordering():
    rng = random.Random(ORDER_SEED)
    cases = [a + '__' + b for a, b in CASES]
    rng.shuffle(cases)
    rows = []
    for case in cases:
        arms = list(POLICIES)
        rng.shuffle(arms)
        rows.extend({'case': case, 'policy': arm, 'replicate': 1,
                     'trial': case + '__' + arm + '__r1'} for arm in arms)
    return rows


def tools_for(policy):
    if policy not in POLICIES:
        raise ValueError('Unknown policy')
    return copy.deepcopy(task.TOOLS + ([] if policy == 'sequential' else [recovery.BATCH_TOOL]))


def initial_messages(prefix, notice, proactive):
    suffix = task.RESUME + '\n' + GUIDANCE + '\n' + notice
    if proactive is not None:
        suffix += '\nRuntime recovery completed before this continuation; actual tool result:\n' + canonical(proactive).decode()
    return copy.deepcopy(prefix) + [{'role': 'user', 'content': suffix}]


def prepare(output, budget=MAX_BUDGET):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Pilot directory exists; no overwrite')
    if type(budget) is not int or not 0 < budget <= MAX_BUDGET:
        raise ValueError('Invalid budget guard')
    config = load_config()
    config.require_model()
    output.mkdir(parents=True)
    protocol = {
        'schema': 'resume-execution/1',
        'design': 'Exploratory mechanism screen; six previously developed synthetic conditions, three arms, one repetition. Not blind holdout or external preregistration.',
        'question': 'Does local recovery execution reduce model round trips beyond an equally available batch tool?',
        'cases': [list(c) for c in CASES], 'policies': list(POLICIES), 'replicates': 1,
        'order_seed': ORDER_SEED, 'order': ordering(),
        'model': config.model, 'base_url': config.base_url,
        'enable_thinking': False, 'temperature': 0, 'parallel_tool_calls': False,
        'max_response_tokens': old.MAX_RESPONSE_TOKENS, 'resume_max_rounds': old.MAX_ROUNDS,
        'budget_guard': budget,
        'budget_reservation': 'Cumulative reported tokens + serialized request bytes + 4096 before each call; not a billing estimate.',
        'tools_by_policy': {p: tools_for(p) for p in POLICIES}, 'guidance': GUIDANCE,
        'code_sha256': code_hashes(),
        'history': 'Scripted real producer executions; all original messages unchanged in every request. Model makes all continuation choices.',
        'comparisons': {'sequential_to_batch': 'Added DAG plan plus batch capability including schema overhead; not a dependency discovery ablation.',
                        'batch_to_proactive': 'Identical tools and common guidance. Same batch execution is performed before first model call if affected results exist.'},
        'execution': 'Only explicitly registered, current-hash-approved trusted read-only fixture producers. Python execution is not a security sandbox. New parent edges fail explicitly. No output-equivalence early cutoff.',
        'proactive_timing': 'Executed once during preparation and frozen with its cache/trace/cost; run restores that state without executing it again. Included in end-to-end local cost.',
        'no_change': 'Batch/proactive messages and tools identical; proactive skips execution and duplicate old answer evidence.',
        'task_data': 'Only synthetic fixture histories and relative-path results sent. No private research text, website source or credentials.',
        'metrics': ['artifact and final answer correctness', 'all provider input plus output tokens', 'cached input as a subset', 'requests', 'producer runs', 'local receipt costs and elapsed time'],
        'failure_policy': 'Stop entire batch on API, protocol, tool, round or budget error; preserve failure, no retry or switch. Completed wrong answers remain scored incorrect.',
        'limitations': ['One model, one local environment, six related microconditions.', 'Local execution shifts work out of the model; it is active recovery, not purely static checking.', 'Historical dependency coverage and producer registration are constrained; arbitrary shell side effects are out of scope.', 'Raw tokens are not verified billed cost.'],
    }
    dump(output / 'protocol.json', protocol)
    try:
        for family, condition in CASES:
            seed = output / 'seeds' / (family + '__' + condition)
            metadata = task.prepare_case(seed, family, condition)
            dump(seed / 'metadata.json', metadata)
            checkpoint = load(seed / 'checkpoint.json')
            approved = {s['id']: {'path': s['program'],
                         'sha256': digest((seed / 'workspace' / s['program']).read_bytes()),
                         'effects': 'read_only'} for s in checkpoint['steps']}
            dump(seed / 'approved_programs.json', approved)
        for entry in protocol['order']:
            seed = output / 'seeds' / entry['case']
            trial = output / 'trials' / entry['trial']
            trial.mkdir(parents=True)
            workspace = trial / 'workspace'
            shutil.copytree(seed / 'workspace', workspace)
            checkpoint, prefix = load(seed / 'checkpoint.json'), load(seed / 'messages.json')
            environment, approved = load(seed / 'environment.json'), load(seed / 'approved_programs.json')
            before = tree(workspace)
            bundle = observed_resume.check(workspace, checkpoint, prefix,
                environment=environment, hmac_key=task.HMAC_KEY)
            executor = recovery.PlanExecutor(workspace, environment, checkpoint, bundle, approved)
            dump(trial / 'plan.json', recovery.plan(checkpoint, bundle, approved))
            proactive = None
            elapsed = 0.0
            if entry['policy'] == 'proactive' and bundle['affected_results']:
                started = time.perf_counter()
                proactive = executor.execute({'name': 'run_resume_plan', 'arguments': {'goal_id': 'report'}})
                elapsed = time.perf_counter() - started
            dump(trial / 'prepared_executor.json', executor.export_state())
            dump(trial / 'proactive.json', {'result': proactive, 'elapsed_seconds': elapsed,
                 'actions': executor.actions, 'receipt_cost': executor.cost})
            if tree(workspace) != before:
                raise AssertionError('Check or proactive recovery mutated workspace')
            notice = observed_resume.render(bundle)
            dump(trial / 'check.json', bundle)
            (trial / 'notice.txt').write_text(notice, encoding='utf-8')
            dump(trial / 'initial_messages.json', initial_messages(prefix, notice, proactive))
            dump(trial / 'initial_workspace_sha256.json', before)
        dump(output / 'prepared.json', {'status': 'prepared', 'model_calls': 0,
             'trials': len(protocol['order']), 'manifest_sha256': tree(output)})
        return protocol
    except Exception as error:
        dump(output / 'failure.json', {'phase': 'prepare', 'error_type': type(error).__name__,
            'error': config.redact(str(error)), 'model_calls': 0})
        raise


class Client(old.Client):
    def __init__(self, output, protocol):
        super().__init__(output, protocol)
        self.policy_by_trial = {e['trial']: e['policy'] for e in protocol['order']}

    def complete(self, messages, folder):
        payload = {'model': self.protocol['model'], 'messages': messages,
                   'tools': tools_for(self.policy_by_trial[folder.name]), 'stream': False,
                   'parallel_tool_calls': False, 'enable_thinking': False, 'temperature': 0,
                   'max_tokens': old.MAX_RESPONSE_TOKENS}
        data = canonical(payload)
        if self.used + len(data) + 4096 > self.protocol['budget_guard']:
            raise RuntimeError('Token budget guard reached; no further request sent')
        self.attempts += 1
        append(folder / 'requests.jsonl', {'request_number': self.attempts,
            'payload': payload, 'payload_sha256': digest(data), 'serialized_bytes': len(data)})
        started = time.perf_counter()
        request = Request(self.config.base_url.rstrip('/') + '/chat/completions',
            data=data, headers={'Content-Type': 'application/json',
                               'Authorization': 'Bearer ' + self.config.api_key}, method='POST')
        try:
            with self.opener.open(request, timeout=60) as response:
                body = json.load(response)
        except HTTPError as error:
            append(folder / 'api_errors.jsonl', {'http_status': error.code,
                'body': self.config.redact(error.read().decode('utf-8', errors='replace'))})
            raise RuntimeError('Model API returned HTTP ' + str(error.code) + '; stopped without retry') from None
        self.responses += 1
        body = json.loads(self.config.redact(json.dumps(body, ensure_ascii=False)))
        append(folder / 'responses.jsonl', {'request_number': self.attempts,
               'response': body, 'elapsed_seconds': time.perf_counter() - started})
        usage = body.get('usage', {})
        cached = strict_usage(usage)
        self.used += usage['total_tokens']
        dump(self.output / 'usage.json', {'attempted_requests': self.attempts,
             'responses': self.responses, 'reported_total_tokens': self.used,
             'budget_guard': self.protocol['budget_guard']})
        message = assistant_message(body)
        print(json.dumps({'request': self.attempts, 'trial': folder.name,
                          'tokens': usage['total_tokens'], 'cumulative_tokens': self.used}), flush=True)
        return message, dict(usage, verified_cached_tokens=cached)


def run(output):
    output = Path(output).resolve()
    protocol = load(output / 'protocol.json')
    if any((output / name).exists() for name in ('started.json', 'failure.json', 'completion.json')):
        raise RuntimeError('Existing run attempt cannot be resumed or retried')
    old.frozen_unchanged(output)
    if code_hashes() != protocol['code_sha256']:
        raise AssertionError('Source changed after preparation')
    client = Client(output, protocol)
    dump(output / 'started.json', {'started_at_unix': time.time(), 'no_retry': True})
    rows, active = [], None
    try:
        for entry in protocol['order']:
            active = entry['trial']
            trial, seed = output / 'trials' / active, output / 'seeds' / entry['case']
            before = load(trial / 'initial_workspace_sha256.json')
            if tree(trial / 'workspace') != before:
                raise AssertionError('Trial workspace changed before request')
            executor = recovery.PlanExecutor(trial / 'workspace', load(seed / 'environment.json'),
                load(seed / 'checkpoint.json'), load(trial / 'check.json'), load(seed / 'approved_programs.json'))
            executor.restore_state(load(trial / 'prepared_executor.json'))
            state = old.run_trial(trial, load(trial / 'initial_messages.json'), executor, client)
            evaluation = task.evaluate(trial / 'workspace', load(seed / 'metadata.json')['expected_report'], state['messages'][-1])
            dump(trial / 'evaluation.json', evaluation)
            after = tree(trial / 'workspace')
            if {k: v for k, v in after.items() if k != 'final_report.json'} != before:
                raise AssertionError('Continuation modified frozen input')
            rows.append({**entry, 'correct': evaluation['success'], 'evaluation': evaluation,
                'usage': state['usage'], 'model_calls': state['model_calls'],
                'tool_calls': len(state['actions']), 'receipt_cost': executor.cost,
                'producer_runs': sum(a['name'] == 'run_observed_program' for a in executor.actions),
                'actions': [{'name': a['name'], 'arguments': a['arguments']} for a in state['actions']]})
            dump(output / 'results.json', rows)
            print(json.dumps({'trial_complete': active, 'correct': evaluation['success'], 'tokens': state['usage']['total_tokens']}), flush=True)
        frozen = old.frozen_unchanged(output)
        if code_hashes() != protocol['code_sha256']:
            raise AssertionError('Code changed during run')
        dump(output / 'completion.json', {'status': 'completed', 'trials': len(rows),
            'attempted_requests': client.attempts, 'responses': client.responses,
            'reported_total_tokens': client.used, 'frozen_files_preserved': frozen})
        return analyze(output)
    except Exception as error:
        dump(output / 'failure.json', {'phase': 'run', 'trial': active,
            'completed_trials': len(rows), 'attempted_requests': client.attempts,
            'responses': client.responses, 'reported_tokens': client.used,
            'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
            'unreported_failed_request_usage': 'unknown, not zero'})
        raise


def analyze(output):
    output = Path(output)
    protocol, rows, completion = (load(output / n) for n in ('protocol.json', 'results.json', 'completion.json'))
    assert completion['status'] == 'completed'
    assert len(rows) == len(protocol['order']) == 18
    old.frozen_unchanged(output)
    assert code_hashes() == protocol['code_sha256']
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens')
    totals, request_ids = dict.fromkeys(keys, 0), []
    for row, entry in zip(rows, protocol['order']):
        assert all(row[k] == v for k, v in entry.items())
        trial, seed = output / 'trials' / row['trial'], output / 'seeds' / row['case']
        state, initial = load(trial / 'state.json'), load(trial / 'initial_messages.json')
        assert initial == initial_messages(load(seed / 'messages.json'), (trial / 'notice.txt').read_text(), load(trial / 'proactive.json')['result'])
        assert state['status'] == 'finished' and state['messages'][:len(initial)] == initial
        reqs = [json.loads(s) for s in (trial / 'requests.jsonl').read_text().splitlines()]
        resps = [json.loads(s) for s in (trial / 'responses.jsonl').read_text().splitlines()]
        assert len(reqs) == len(resps) == row['model_calls']
        sums, cursor, actions = dict.fromkeys(keys, 0), len(initial), []
        for req, resp in zip(reqs, resps):
            payload = req['payload']
            assert req['request_number'] == resp['request_number']
            assert digest(canonical(payload)) == req['payload_sha256'] and len(canonical(payload)) == req['serialized_bytes']
            assert totals['total_tokens'] + sums['total_tokens'] + req['serialized_bytes'] + 4096 <= protocol['budget_guard']
            assert payload == {'model': protocol['model'], 'messages': state['messages'][:cursor],
                'tools': tools_for(row['policy']), 'stream': False, 'parallel_tool_calls': False,
                'enable_thinking': False, 'temperature': 0, 'max_tokens': old.MAX_RESPONSE_TOKENS}
            usage = resp['response']['usage']
            cached = strict_usage(usage)
            for k in keys[:3]:
                sums[k] += usage[k]
            sums['cached_tokens'] += cached
            msg = assistant_message(resp['response'])
            assert msg == state['messages'][cursor]
            cursor += 1
            if msg.get('tool_calls'):
                assert len(msg['tool_calls']) == 1
                call, tool = msg['tool_calls'][0], state['messages'][cursor]
                assert tool['role'] == 'tool' and tool['tool_call_id'] == call['id']
                actions.append({'tool_call_id': call['id'], 'name': call['function']['name'],
                    'arguments': json.loads(call['function']['arguments']), 'result': json.loads(tool['content'])})
                cursor += 1
            request_ids.append(req['request_number'])
        assert cursor == len(state['messages'])
        assert actions == state['actions'] and len(actions) == row['tool_calls']
        assert sums == state['usage'] == row['usage']
        evaluation = task.evaluate(trial / 'workspace', load(seed / 'metadata.json')['expected_report'], state['messages'][-1])
        assert evaluation == row['evaluation'] == load(trial / 'evaluation.json')
        assert row['correct'] == evaluation['success']
        trace = load(trial / 'execution_trace.json')
        assert trace['receipt_cost'] == row['receipt_cost']
        assert row['producer_runs'] == sum(a['name'] == 'run_observed_program' for a in trace['actions'])
        for k in keys:
            totals[k] += sums[k]
    assert request_ids == list(range(1, len(request_ids) + 1))
    assert len(request_ids) == completion['attempted_requests'] == completion['responses']
    assert totals['total_tokens'] == completion['reported_total_tokens']
    arms = {}
    for arm in POLICIES:
        selected = [r for r in rows if r['policy'] == arm]
        arms[arm] = {'trials': len(selected), 'correct': sum(r['correct'] for r in selected),
            'requests': sum(r['model_calls'] for r in selected),
            'producer_runs': sum(r['producer_runs'] for r in selected),
            'usage': {k: sum(r['usage'][k] for r in selected) for k in keys}}
    comparisons = {}
    for a, b in (('sequential', 'batch'), ('batch', 'proactive'), ('sequential', 'proactive')):
        av, bv = arms[a]['usage']['total_tokens'], arms[b]['usage']['total_tokens']
        comparisons[a + '_to_' + b] = {'token_reduction': av - bv, 'token_reduction_percent': 100 * (av - bv) / av,
            'both_arms_all_correct': arms[a]['correct'] == arms[a]['trials'] and arms[b]['correct'] == arms[b]['trials']}
    return {'schema': 'resume-execution-analysis/1', 'status': 'completed', 'trials': len(rows),
        'correct': sum(r['correct'] for r in rows), 'requests': len(request_ids), 'usage': totals,
        'uncached_prompt_tokens': totals['prompt_tokens'] - totals['cached_tokens'],
        'arms': arms, 'comparisons': comparisons, 'all_trials_included': True,
        'limitations': protocol['limitations']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'run', 'analyze'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=MAX_BUDGET)
    args = parser.parse_args()
    if args.mode == 'prepare':
        protocol = prepare(args.output, args.budget)
        print(json.dumps({'prepared_trials': len(protocol['order']), 'model_calls': 0}))
    elif args.mode == 'run':
        result = run(args.output)
        dump(args.output / 'summary.json', result)
        print(json.dumps(result))
    else:
        print(json.dumps(analyze(args.output), indent=2))


if __name__ == '__main__':
    main()
