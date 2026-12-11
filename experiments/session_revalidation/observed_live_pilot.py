"""Paired live continuations over real, scripted observation histories.

Only the existing observed-resume notice differs between arms. No retries,
provider switches, history trimming, answer injection, or adaptive arm choice.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from agentip.config import load_config
from agentip.model import NoRedirect, assistant_message
from experiments.session_revalidation.evidence_pilot import strict_usage
from experiments.session_revalidation import observed_resume
from experiments.session_revalidation import observed_live_task as task


ROOT = Path(__file__).resolve().parents[2]
CASES = (('control', 'unchanged'), ('history', 'pre_pause_drift'),
         ('directory', 'matching_added'), ('sqlite', 'cited_row_changed'),
         ('sqlite', 'uncited_row_changed'), ('source', 'comment_only'))
POLICIES = ('baseline', 'notice')
REPLICATES = 2
ORDER_SEED = 101124
MAX_ROUNDS = 12
MAX_RESPONSE_TOKENS = 1200
MAX_BUDGET = 250_000
CODE_FILES = (
    'agentip/config.py', 'agentip/model.py', 'agentip/tools.py',
    'experiments/session_revalidation/resource_adapters.py',
    'experiments/session_revalidation/receipt_tools.py',
    'experiments/session_revalidation/observed_resume.py',
    'experiments/session_revalidation/observed_resume_benchmark.py',
    'experiments/session_revalidation/evidence_pilot.py',
    'experiments/session_revalidation/observed_live_task.py',
    'experiments/session_revalidation/test_observed_live_task.py',
    'experiments/session_revalidation/observed_live_pilot.py',
    'experiments/session_revalidation/test_observed_live_pilot.py',
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as handle:
        handle.write(canonical(value).decode('utf-8') + '\n')


def tree(root):
    root = Path(root)
    rows = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlink outside pilot scope')
        if path.is_file():
            rows[str(path.relative_to(root))] = digest(path.read_bytes())
    return rows


def code_hashes():
    return {name: digest((ROOT / name).read_bytes()) for name in CODE_FILES}


def trial_name(case, policy, replicate):
    return case + '__' + policy + '__r' + str(replicate)


def ordering():
    rng = random.Random(ORDER_SEED)
    blocks = [(family + '__' + condition, replicate)
              for replicate in range(1, REPLICATES + 1) for family, condition in CASES]
    rng.shuffle(blocks)
    result = []
    for case, replicate in blocks:
        arms = list(POLICIES)
        rng.shuffle(arms)
        result.extend({'case': case, 'policy': arm, 'replicate': replicate,
                       'trial': trial_name(case, arm, replicate)} for arm in arms)
    return result


def initial_messages(prefix, notice, policy):
    if policy not in POLICIES:
        raise ValueError('Unknown experimental policy')
    suffix = task.RESUME
    if policy == 'notice':
        suffix += '\n' + notice
    return copy.deepcopy(prefix) + [{'role': 'user', 'content': suffix}]


def prepare(output, budget=MAX_BUDGET):
    """Freeze every input before the first external model request."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Pilot directory already exists; no overwrite')
    if type(budget) is not int or not 0 < budget <= MAX_BUDGET:
        raise ValueError('Invalid pilot token budget guard')
    config = load_config()
    config.require_model()
    output.mkdir(parents=True)
    protocol = {
        'schema': 'observed-live/1', 'design': 'Exploratory paired pilot, selected after synthetic mechanism results; not blind holdout or external preregistration.',
        'question': 'Can automatically recorded dependency notices change real-model continuation cost while retaining correctness?',
        'cases': [list(c) for c in CASES], 'policies': list(POLICIES),
        'replicates': REPLICATES, 'order_seed': ORDER_SEED, 'order': ordering(),
        'order_method': 'Shuffle case/replicate blocks, then shuffle the two arms within each block.',
        'model': config.model, 'base_url': config.base_url,
        'enable_thinking': False, 'temperature': 0, 'parallel_tool_calls': False,
        'max_response_tokens': MAX_RESPONSE_TOKENS, 'resume_max_rounds': MAX_ROUNDS,
        'budget_guard': budget, 'budget_reservation': 'Before each request: cumulative reported tokens + serialized request bytes + 4096 <= guard. Conservative operational reservation, not verified billing.',
        'system': task.SYSTEM, 'task': task.TASK, 'resume': task.RESUME,
        'tools': task.TOOLS, 'code_sha256': code_hashes(),
        'history': 'Real producer executions and automatic receipts; history tool choices are scripted, not previous model decisions. Full original prefix retained in every request.',
        'comparison': 'Same prefix, tool semantics, guidance, current workspace, checkpoint and checker. Only existing render(check) text is added to the candidate resume message.',
        'task_data': 'Only synthetic fixtures and their relative-path tool responses are sent. No research chat, user website source, config or credentials in payload.',
        'primary_metrics': ['independent artifact and final-answer correctness', 'provider cumulative input plus output tokens'],
        'secondary_metrics': ['cached input as subset', 'requests', 'tool actions', 'stale answer', 'local record/pause/check costs'],
        'failure_policy': 'API/protocol/tool/round/budget error stops the whole run and persists the failure. No retry or provider/strategy switch. A completed but wrong business answer stays scored incorrect and does not silently trigger repair.',
        'scope': 'Six synthetic conditions, three small workflow patterns on one local environment; no generalization or adversarial completeness claim.',
    }
    dump(output / 'protocol.json', protocol)
    cases = {}
    try:
        for family, condition in CASES:
            case = family + '__' + condition
            folder = output / 'seeds' / case
            metadata = task.prepare_case(folder, family, condition)
            dump(folder / 'metadata.json', metadata)
            cases[case] = metadata
        for entry in protocol['order']:
            case = entry['case']
            seed = output / 'seeds' / case
            trial = output / 'trials' / entry['trial']
            trial.mkdir(parents=True)
            workspace = trial / 'workspace'
            shutil.copytree(seed / 'workspace', workspace)
            checkpoint, prefix = load(seed / 'checkpoint.json'), load(seed / 'messages.json')
            environment = load(seed / 'environment.json')
            before = tree(workspace)
            bundle = observed_resume.check(workspace, checkpoint, prefix,
                environment=environment, hmac_key=task.HMAC_KEY)
            if tree(workspace) != before:
                raise AssertionError('Static check mutated workspace')
            notice = observed_resume.render(bundle)
            dump(trial / 'check.json', bundle)
            (trial / 'notice.txt').write_text(notice, encoding='utf-8')
            messages = initial_messages(prefix, notice, entry['policy'])
            if messages[:-1] != prefix:
                raise AssertionError('Historical prefix changed')
            dump(trial / 'initial_messages.json', messages)
            dump(trial / 'initial_workspace_sha256.json', before)
        frozen = tree(output)
        dump(output / 'prepared.json', {'status': 'prepared', 'model_calls': 0,
             'trials': len(protocol['order']), 'manifest_sha256': frozen})
        return protocol
    except Exception as error:
        dump(output / 'failure.json', {'phase': 'prepare', 'error_type': type(error).__name__,
             'error': config.redact(str(error)), 'reported_tokens': 0, 'attempted_requests': 0})
        raise


class Client:
    def __init__(self, output, protocol):
        self.config = load_config()
        self.config.require_model()
        if (self.config.model != protocol['model'] or self.config.base_url != protocol['base_url']):
            raise ValueError('Configured model or endpoint differs from frozen protocol')
        self.output, self.protocol = Path(output), protocol
        self.opener = build_opener(NoRedirect())
        self.used, self.attempts, self.responses = 0, 0, 0

    def complete(self, messages, folder):
        payload = {'model': self.protocol['model'], 'messages': messages,
                   'tools': task.TOOLS, 'stream': False, 'parallel_tool_calls': False,
                   'enable_thinking': False, 'temperature': 0,
                   'max_tokens': MAX_RESPONSE_TOKENS}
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


def run_trial(trial, initial, executor, client):
    state = {'status': 'running', 'messages': copy.deepcopy(initial), 'actions': [],
             'model_calls': 0, 'usage': {'prompt_tokens': 0, 'completion_tokens': 0,
                                      'total_tokens': 0, 'cached_tokens': 0}}
    dump(trial / 'state.json', state)
    try:
        for _ in range(MAX_ROUNDS):
            message, usage = client.complete(state['messages'], trial)
            state['model_calls'] += 1
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                state['usage'][key] += usage[key]
            state['usage']['cached_tokens'] += usage['verified_cached_tokens']
            state['messages'].append(message)
            calls = message.get('tool_calls') or []
            dump(trial / 'state.json', state)
            if not calls:
                state['status'] = 'finished'
                break
            if len(calls) != 1:
                raise ValueError('Exactly one tool per response is permitted')
            call = calls[0]
            result = executor.execute(call)
            action = {'tool_call_id': call['id'], 'name': call['function']['name'],
                      'arguments': json.loads(call['function']['arguments']), 'result': result}
            state['actions'].append(action)
            append(trial / 'tools.jsonl', action)
            state['messages'].append({'role': 'tool', 'tool_call_id': call['id'],
                                     'content': canonical(result).decode()})
            dump(trial / 'state.json', state)
        else:
            raise RuntimeError('Round limit reached without final answer')
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__,
                     error=client.config.redact(str(error)))
        raise
    finally:
        dump(trial / 'state.json', state)
        dump(trial / 'execution_trace.json', {'actions': getattr(executor, 'actions', []),
             'receipt_cost': getattr(executor, 'cost', {}),
             'cost_scope': 'Receipt counters plus separately itemized direct text reads in actions; full-tree integrity scans excluded.'})
    return state


def frozen_unchanged(output):
    manifest = load(output / 'prepared.json')['manifest_sha256']
    missing, changed = [], []
    for name, expected in manifest.items():
        path = output / name
        if not path.is_file():
            missing.append(name)
        elif digest(path.read_bytes()) != expected:
            changed.append(name)
    if missing or changed:
        raise AssertionError('Frozen artifact changed: ' + str((missing, changed)))
    return len(manifest)


def run(output):
    output = Path(output).resolve()
    protocol = load(output / 'protocol.json')
    if any((output / name).exists() for name in ('started.json', 'failure.json', 'completion.json')):
        raise RuntimeError('Existing run attempt cannot be resumed or retried')
    frozen_unchanged(output)
    if code_hashes() != protocol['code_sha256']:
        raise AssertionError('Source changed after preparation')
    client = Client(output, protocol)
    dump(output / 'started.json', {'started_at_unix': time.time(), 'no_retry': True})
    rows, active = [], None
    try:
        for entry in protocol['order']:
            active = entry['trial']
            trial, seed = output / 'trials' / active, output / 'seeds' / entry['case']
            initial_hashes = load(trial / 'initial_workspace_sha256.json')
            if tree(trial / 'workspace') != initial_hashes:
                raise AssertionError('Trial workspace changed before first request')
            executor = task.Executor(trial / 'workspace', load(seed / 'environment.json'),
                                     load(seed / 'checkpoint.json'))
            state = run_trial(trial, load(trial / 'initial_messages.json'), executor, client)
            metadata = load(seed / 'metadata.json')
            evaluation = task.evaluate(trial / 'workspace', metadata['expected_report'], state['messages'][-1])
            dump(trial / 'evaluation.json', evaluation)
            after = tree(trial / 'workspace')
            if {k: v for k, v in after.items() if k != 'final_report.json'} != initial_hashes:
                raise AssertionError('Continuation modified a frozen input')
            bundle = load(trial / 'check.json')
            row = {**entry, 'correct': evaluation['success'], 'evaluation': evaluation,
                   'usage': state['usage'], 'model_calls': state['model_calls'],
                   'tool_calls': len(state['actions']),
                   'actions': [{'name': a['name'], 'arguments': a['arguments']} for a in state['actions']],
                   'check_cost': bundle['cost'], 'notice_bytes': len((trial / 'notice.txt').read_bytes()),
                   'initial_messages_sha256': digest(canonical(load(trial / 'initial_messages.json')))}
            rows.append(row)
            dump(output / 'results.json', rows)
            print(json.dumps({'trial_complete': active, 'correct': row['correct'],
                              'tokens': row['usage']['total_tokens']}), flush=True)
        frozen_count = frozen_unchanged(output)
        if code_hashes() != protocol['code_sha256']:
            raise AssertionError('Code changed during formal run')
        dump(output / 'completion.json', {'status': 'completed', 'trials': len(rows),
             'attempted_requests': client.attempts, 'responses': client.responses,
             'reported_total_tokens': client.used, 'frozen_files_preserved': frozen_count})
        return analyze(output)
    except Exception as error:
        dump(output / 'failure.json', {'phase': 'run', 'trial': active,
             'completed_trials': len(rows), 'attempted_requests': client.attempts,
             'responses': client.responses, 'reported_tokens': client.used,
             'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
             'unreported_failed_request_usage': 'unknown, not counted as zero'})
        raise


def analyze(output):
    """Read-only analysis; results saved separately by the command entrypoint."""
    output = Path(output)
    protocol, rows = load(output / 'protocol.json'), load(output / 'results.json')
    completion = load(output / 'completion.json')
    assert completion['status'] == 'completed'
    assert len(rows) == len(protocol['order']) == len(CASES) * len(POLICIES) * REPLICATES
    frozen_unchanged(output)
    assert code_hashes() == protocol['code_sha256']
    totals = {key: 0 for key in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens')}
    requests, groups, pairs = [], [], []
    for row, entry in zip(rows, protocol['order']):
        assert all(row[key] == value for key, value in entry.items())
        trial = output / 'trials' / row['trial']
        seed = output / 'seeds' / row['case']
        state, initial = load(trial / 'state.json'), load(trial / 'initial_messages.json')
        prefix = load(seed / 'messages.json')
        assert initial == initial_messages(prefix, (trial / 'notice.txt').read_text(), row['policy'])
        assert state['messages'][:len(initial)] == initial and state['status'] == 'finished'
        reqs = [json.loads(s) for s in (trial / 'requests.jsonl').read_text().splitlines()]
        responses = [json.loads(s) for s in (trial / 'responses.jsonl').read_text().splitlines()]
        assert len(reqs) == len(responses) == row['model_calls']
        cursor, actions = len(initial), []
        sums = {k: 0 for k in totals}
        for req, response in zip(reqs, responses):
            payload = req['payload']
            assert req['request_number'] == response['request_number']
            assert digest(canonical(payload)) == req['payload_sha256']
            assert len(canonical(payload)) == req['serialized_bytes']
            assert totals['total_tokens'] + sums['total_tokens'] + req['serialized_bytes'] + 4096 <= protocol['budget_guard']
            assert payload['messages'] == state['messages'][:cursor]
            assert payload['tools'] == task.TOOLS
            assert payload['model'] == protocol['model']
            assert payload['enable_thinking'] is False and payload['temperature'] == 0
            assert payload['stream'] is False and payload['parallel_tool_calls'] is False
            assert payload['max_tokens'] == protocol['max_response_tokens']
            usage = response['response']['usage']
            cached = strict_usage(usage)
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                sums[key] += usage[key]
            sums['cached_tokens'] += cached
            message = assistant_message(response['response'])
            assert message == state['messages'][cursor]
            cursor += 1
            calls = message.get('tool_calls') or []
            if calls:
                assert len(calls) == 1
                tool = state['messages'][cursor]
                assert tool['role'] == 'tool' and tool['tool_call_id'] == calls[0]['id']
                actions.append({'tool_call_id': calls[0]['id'], 'name': calls[0]['function']['name'],
                                'arguments': json.loads(calls[0]['function']['arguments']),
                                'result': json.loads(tool['content'])})
                cursor += 1
            requests.append(req['request_number'])
        assert cursor == len(state['messages'])
        assert actions == state['actions'] and len(actions) == row['tool_calls']
        tool_rows = [json.loads(s) for s in (trial / 'tools.jsonl').read_text().splitlines()] if actions else []
        assert tool_rows == actions
        assert sums == row['usage'] == state['usage']
        metadata = load(seed / 'metadata.json')
        evaluation = task.evaluate(trial / 'workspace', metadata['expected_report'], state['messages'][-1])
        assert evaluation == row['evaluation'] == load(trial / 'evaluation.json')
        assert row['correct'] == evaluation['success']
        for key in totals:
            totals[key] += sums[key]
    assert requests == list(range(1, len(requests) + 1))
    assert len(requests) == completion['attempted_requests'] == completion['responses']
    assert totals['total_tokens'] == completion['reported_total_tokens']
    for family, condition in CASES:
        case = family + '__' + condition
        for policy in POLICIES:
            selected = [r for r in rows if r['case'] == case and r['policy'] == policy]
            groups.append({'case': case, 'policy': policy, 'n': len(selected),
                'correct': sum(r['correct'] for r in selected),
                'tokens': [r['usage']['total_tokens'] for r in selected],
                'model_calls': [r['model_calls'] for r in selected],
                'mean_tokens': statistics.mean(r['usage']['total_tokens'] for r in selected)})
        for rep in range(1, REPLICATES + 1):
            arms = {r['policy']: r for r in rows if r['case'] == case and r['replicate'] == rep}
            baseline = arms['baseline']['usage']['total_tokens']
            notice = arms['notice']['usage']['total_tokens']
            pairs.append({'case': case, 'replicate': rep,
                'both_correct': all(r['correct'] for r in arms.values()),
                'baseline_tokens': baseline, 'notice_tokens': notice,
                'saved_tokens': baseline - notice,
                'saving_percent': 100 * (baseline - notice) / baseline})
    arm_totals = {policy: sum(r['usage']['total_tokens'] for r in rows if r['policy'] == policy)
                  for policy in POLICIES}
    return {'schema': 'observed-live-analysis/1', 'status': 'completed',
            'trials': len(rows), 'correct': sum(r['correct'] for r in rows),
            'requests': len(requests), 'usage': totals,
            'uncached_prompt_tokens': totals['prompt_tokens'] - totals['cached_tokens'],
            'groups': groups, 'pairs': pairs, 'arm_total_tokens': arm_totals,
            'aggregate_saving_percent': 100 * (arm_totals['baseline'] - arm_totals['notice']) / arm_totals['baseline'],
            'all_trials_included': True, 'preparation_model_calls': 0,
            'limitations': ['Small scripted histories and synthetic tasks; actual continuation choices come from the live model.',
                'Only notice visibility is compared, not automatic vs complete manual dependency discovery.',
                'Provider tokens include cached input; not a verified fee or quota conversion.',
                'Two repetitions are descriptive, not evidence of stable task/environment generalization.']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'run', 'analyze'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=MAX_BUDGET)
    args = parser.parse_args()
    if args.mode == 'prepare':
        result = prepare(args.output, args.budget)
        print(json.dumps({'prepared_trials': len(result['order']), 'model_calls': 0}))
    elif args.mode == 'run':
        result = run(args.output)
        dump(args.output / 'summary.json', result)
        print(json.dumps({k: result[k] for k in ('trials', 'correct', 'requests', 'usage')}))
    else:
        print(json.dumps(analyze(args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
