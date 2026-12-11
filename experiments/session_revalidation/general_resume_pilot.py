"""Frozen cross-workflow resume experiment; synthetic, executed tool history.

The guard receives no scenario name or answer oracle. Its three renderings use
the same checkpoint, current evidence, full history, tools and instructions.
No seed model calls, retries, automatic repairs, or provider substitutions.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import statistics
import sys

from agentip.config import load_config
from agentip.model import assistant_message
from experiments.session_revalidation.core import Recorder
from experiments.session_revalidation.evidence_pilot import (
    CODE_FILES as PRIOR_CODE_FILES, PROJECT, StrictBudgetClient, strict_usage,
)
from experiments.session_revalidation.live_pilot import (
    SYSTEM, RESUME, RecordedTools, hash_bytes, message_hash, run_segment, write_json,
)
from experiments.session_revalidation import resume_guard as guard
from experiments.session_revalidation import resume_scenarios as scenarios
from experiments.session_revalidation.warning_ablation import load, tree_hashes


SCENARIOS = ('cohort', 'literature', 'validation')
POLICIES = ('notice', 'current', 'reuse')
REPLICATES = 2
ORDER_SEED = 101114
MAX_BUDGET = 400_000
REFERENCE = PROJECT / 'runs/session-revalidation-evidence-guidance-20261011/protocol.json'
SHARED = ('以下是程序检查的有限文件范围与证据，未覆盖对象的状态未知。'
          '对于程序已提供并核验的当前完整正文，以及明确标为可复用且仍在历史里的完整观察，'
          '直接使用，不要仅为再次确认同一正文而重复读取。'
          '失效观察不能作为当前答案依据；未提供的内容仍按原任务需要获取，完成并核对最终产物。')
CODE_FILES = tuple(dict.fromkeys((*PRIOR_CODE_FILES,
    'experiments/session_revalidation/pause_checkpoint.py',
    'experiments/session_revalidation/resume_guard.py',
    'experiments/session_revalidation/resume_scenarios.py',
    'experiments/session_revalidation/general_resume_pilot.py')))


def code_hashes():
    return {p: hash_bytes((PROJECT / p).read_bytes()) for p in CODE_FILES}


def trial_name(scenario, policy, replicate):
    return f'{scenario}__{policy}__r{replicate}'


def order():
    rng = random.Random(ORDER_SEED)
    result = []
    for replicate in range(1, REPLICATES + 1):
        tasks = list(SCENARIOS)
        rng.shuffle(tasks)
        for scenario in tasks:
            policies = list(POLICIES)
            rng.shuffle(policies)
            result.extend([scenario, p, replicate] for p in policies)
    return result


def build_seed(folder, scenario):
    """Execute a declared synthetic history, never claim it was model sampled."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    workspace = folder / 'workspace'
    spec = scenarios.create(workspace, scenario)
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': spec['task']}]
    recorder = Recorder(workspace, folder / 'observations.sqlite3')
    try:
        executor = RecordedTools(workspace, spec['scripts'], recorder)
        for call in spec['actions']:
            result = executor.execute(call)
            messages.extend([
                {'role': 'assistant', 'content': '', 'tool_calls': [copy.deepcopy(call)]},
                {'role': 'tool', 'tool_call_id': call['id'],
                 'content': json.dumps(result, ensure_ascii=False)},
            ])
        recording_bytes = recorder.capture_bytes
    finally:
        recorder.close()
    checkpoint = guard.capture(workspace, folder / 'observations.sqlite3', messages,
                               spec['pause_goals'], file_budget=128, window=4,
                               include_recent=True, watch_paths=spec['watch_paths'])
    write_json(folder / 'spec.json', spec)
    write_json(folder / 'messages.json', messages)
    write_json(folder / 'checkpoint.json', checkpoint)
    write_json(folder / 'summary.json', {
        'history_origin': 'scripted tool calls executed against synthetic fixture, not a natural model trajectory',
        'scenario': scenario, 'model_calls': 0, 'provider_tokens': 0,
        'tool_calls': len(spec['actions']), 'messages_sha256': message_hash(messages),
        'recording_workspace_bytes': recording_bytes,
        'workspace_sha256': tree_hashes(workspace),
    })
    return spec, messages, checkpoint


def messages_for(prefix, bundle, policy):
    return copy.deepcopy(prefix) + [{'role': 'user',
        'content': RESUME + '\n' + SHARED + '\n' + guard.render(bundle, policy)}]


def manifest(root, protocol):
    names = ['protocol.json', 'seed_sha256.json']
    names += [trial_name(*entry) + '/' + name for entry in protocol['order']
              for name in ('initial_messages.json', 'bundle.json', 'initial_workspace_sha256.json')]
    return {name: hash_bytes((root / name).read_bytes()) for name in names}


def prepare(root, budget=MAX_BUDGET):
    root = Path(root).resolve()
    if type(budget) is not int or not 0 < budget <= MAX_BUDGET:
        raise ValueError('Budget must be a positive integer no greater than 400000')
    root.mkdir(parents=True, exist_ok=False)
    client, active = StrictBudgetClient(root, budget), None
    try:
        reference = load(REFERENCE)
        if client.config.base_url != reference['base_url'] or client.config.model != reference['model']:
            raise ValueError('Configured model or endpoint differs from the previously used Token Plan')
        protocol = {
            'design': 'Exploratory three-rendering comparison on three distinct synthetic file workflows',
            'history_origin': 'Scripted, real fixture tool execution; no model-generated preparation',
            'scenarios': list(SCENARIOS), 'condition': 'main_changed', 'policies': list(POLICIES),
            'replicates': REPLICATES, 'order_seed': ORDER_SEED, 'order': order(),
            'order_method': 'Random task order within replicate, random rendering order within each task block',
            'model': client.config.model, 'base_url': client.config.base_url,
            'temperature': 0, 'enable_thinking': False, 'max_response_tokens': 1600,
            'max_rounds': 20, 'budget_guard': budget, 'shared_instruction': SHARED,
            'scope': {'goals': 'declared produced artifacts before mutation', 'include_recent': True,
                      'window': 4, 'file_budget': 128, 'watch_paths': 'declared before mutation',
                      'content_limit': 4096},
            'selection_rule': 'cohort, literature and validation fixed before observing any trial outcome; manuscript offline only',
            'failure_policy': 'Halt on API/protocol/tool errors and preserve evidence; incorrect final artifacts remain in results; never retry',
            'metrics': ['independent correctness', 'sum provider input and output tokens including cached input',
                        'model requests', 'read_file actions', 'local detection bytes'],
            'code_sha256': code_hashes(),
        }
        write_json(root / 'protocol.json', protocol)
        for scenario in SCENARIOS:
            active = 'seed/' + scenario
            build_seed(root / 'seeds' / scenario, scenario)
        seed_hashes = tree_hashes(root / 'seeds')
        write_json(root / 'seed_sha256.json', seed_hashes)
        for scenario, policy, replicate in protocol['order']:
            active = trial_name(scenario, policy, replicate)
            seed = root / 'seeds' / scenario
            trial = root / active
            trial.mkdir()
            workspace = trial / 'workspace'
            shutil.copytree(seed / 'workspace', workspace)
            scenarios.mutate(workspace, scenario, 'main_changed')
            initial = tree_hashes(workspace)
            write_json(trial / 'initial_workspace_sha256.json', initial)
            prefix = load(seed / 'messages.json')
            bundle = guard.check(workspace, seed / 'observations.sqlite3', prefix,
                                 load(seed / 'checkpoint.json'), content_limit=4096)
            assert tree_hashes(workspace) == initial
            write_json(trial / 'bundle.json', bundle)
            messages = messages_for(prefix, bundle, policy)
            assert messages[:-1] == prefix
            # Credential is never written to an outgoing message or artifact.
            if client.config.api_key and client.config.api_key in json.dumps(messages, ensure_ascii=False):
                raise ValueError('Configuration credential unexpectedly present in synthetic messages')
            write_json(trial / 'initial_messages.json', messages)
        assert tree_hashes(root / 'seeds') == seed_hashes
        write_json(root / 'prepared.json', {'status': 'prepared', 'trials': len(protocol['order']),
            'model_calls': 0, 'manifest_sha256': manifest(root, protocol)})
        return protocol
    except Exception as error:
        write_json(root / 'failure.json', {'phase': 'prepare', 'trial': active,
            'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
            'attempted_requests': client.calls, 'reported_tokens': client.used})
        raise


def run(root, budget=MAX_BUDGET):
    root = Path(root).resolve()
    if not root.exists():
        prepare(root, budget)
    protocol = load(root / 'protocol.json')
    assert load(root / 'prepared.json')['manifest_sha256'] == manifest(root, protocol)
    assert protocol['code_sha256'] == code_hashes()
    if protocol['budget_guard'] != budget:
        raise ValueError('Budget differs from frozen protocol')
    if any((root / n).exists() for n in ('usage.json', 'results.json', 'failure.json', 'completion.json')):
        raise FileExistsError('This batch has already been attempted; retries forbidden')
    if any((root / trial_name(*entry) / n).exists() for entry in protocol['order']
           for n in ('requests.jsonl', 'responses.jsonl')):
        raise FileExistsError('This batch contains an earlier request attempt')
    assert tree_hashes(root / 'seeds') == load(root / 'seed_sha256.json')
    client, rows, active = StrictBudgetClient(root, budget), [], None
    try:
        if client.config.base_url != protocol['base_url'] or client.config.model != protocol['model']:
            raise ValueError('Model or endpoint changed after preparation')
        for scenario, policy, replicate in protocol['order']:
            active = trial_name(scenario, policy, replicate)
            trial, seed = root / active, root / 'seeds' / scenario
            spec = load(seed / 'spec.json')
            workspace = trial / 'workspace'
            initial = load(trial / 'initial_workspace_sha256.json')
            assert tree_hashes(workspace) == initial
            executor = RecordedTools(workspace, spec['scripts'], starting_seq=len(spec['actions']))
            finished = run_segment(trial, load(trial / 'initial_messages.json'), executor,
                                   client, protocol['max_rounds'])
            evaluation = scenarios.evaluate(workspace, scenario)
            write_json(trial / 'evaluation.json', evaluation)
            assert all(hash_bytes((workspace / p).read_bytes()) == initial[p] for p in spec['immutable_paths'])
            assert hash_bytes((workspace / 'archive.json').read_bytes()) == initial['archive.json']
            actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']}
                       for c in finished['tool_calls']]
            row = {'trial': active, 'scenario': scenario, 'policy': policy, 'replicate': replicate,
                   'condition': 'main_changed', 'correct': evaluation['correct'],
                   'status': finished['status'], 'usage': finished['usage'],
                   'model_calls': finished['model_calls'], 'actions': actions}
            rows.append(row)
            write_json(root / 'results.json', rows)
            print(json.dumps({'trial_complete': active, 'correct': row['correct'],
                              'resume_tokens': row['usage']['total_tokens']}), flush=True)
        assert tree_hashes(root / 'seeds') == load(root / 'seed_sha256.json')
        write_json(root / 'completion.json', {'status': 'completed', 'trials': len(rows),
            'requests': client.calls, 'resume_tokens': client.used, 'seed_preserved': True})
    except Exception as error:
        write_json(root / 'failure.json', {'phase': 'run', 'trial': active, 'completed_trials': len(rows),
            'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
            'attempted_requests': client.calls, 'reported_tokens': client.used})
        raise


def analyze(root):
    root = Path(root).resolve()
    protocol, complete, rows = (load(root / p) for p in ('protocol.json', 'completion.json', 'results.json'))
    assert protocol['code_sha256'] == code_hashes()
    assert protocol['order'] == order() and protocol['order_seed'] == ORDER_SEED
    assert protocol['scenarios'] == list(SCENARIOS) and protocol['policies'] == list(POLICIES)
    assert protocol['shared_instruction'] == SHARED
    assert protocol['replicates'] == REPLICATES and protocol['condition'] == 'main_changed'
    assert load(root / 'prepared.json')['manifest_sha256'] == manifest(root, protocol)
    assert load(root / 'prepared.json')['model_calls'] == 0
    assert tree_hashes(root / 'seeds') == load(root / 'seed_sha256.json')
    assert len(rows) == complete['trials'] == len(protocol['order']) == 18
    assert complete['status'] == 'completed'
    totals = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    cached = calls = 0
    ledger, inputs, bundles, request_ids = [], {}, {}, []
    for row, entry in zip(rows, protocol['order']):
        scenario, policy, replicate = entry
        assert row['trial'] == trial_name(*entry)
        assert (row['scenario'], row['policy'], row['replicate']) == (scenario, policy, replicate)
        trial, seed = root / row['trial'], root / 'seeds' / scenario
        prefix, spec = load(seed / 'messages.json'), load(seed / 'spec.json')
        initial, state, bundle = (load(trial / p) for p in ('initial_messages.json', 'state.json', 'bundle.json'))
        assert initial == messages_for(prefix, bundle, policy) and initial[:-1] == prefix
        assert state['messages'][:len(initial)] == initial and row['status'] == state['status'] == 'finished'
        responses = [json.loads(line) for line in (trial / 'responses.jsonl').read_text().splitlines()]
        requests = [json.loads(line) for line in (trial / 'requests.jsonl').read_text().splitlines()]
        assert len(responses) == len(requests) == row['model_calls'] == state['model_calls']
        tally = dict.fromkeys(totals, 0)
        cursor, cache = len(initial), 0
        for request, response in zip(requests, responses):
            body = response['response']
            cache += strict_usage(body['usage'])
            for key in tally:
                tally[key] += body['usage'][key]
            assert request['message_count'] == cursor
            assert request['messages_sha256'] == message_hash(state['messages'][:cursor])
            message = assistant_message(body)
            assert message == state['messages'][cursor]
            cursor += 1
            tool_calls = message.get('tool_calls') or []
            assert len(tool_calls) <= 1
            for call in tool_calls:
                result = state['messages'][cursor]
                assert result['role'] == 'tool' and result['tool_call_id'] == call['id']
                assert json.loads(result['content'])['ok'] is True
                cursor += 1
            request_ids.append(request['request_number'])
        assert cursor == len(state['messages']) and tally == row['usage'] == state['usage']
        actions = [c for m in state['messages'][len(initial):] if m['role'] == 'assistant'
                   for c in m.get('tool_calls', [])]
        assert actions == state['tool_calls']
        assert row['actions'] == [{'name': c['function']['name'],
                                  'path': json.loads(c['function']['arguments'])['path']} for c in actions]
        hashes = load(trial / 'initial_workspace_sha256.json')
        seed_hashes = load(seed / 'summary.json')['workspace_sha256']
        assert set(hashes) == set(seed_hashes)
        assert [p for p in sorted(hashes) if hashes[p] != seed_hashes[p]] == [spec['mutation_path']]
        assert all(hash_bytes((trial / 'workspace' / p).read_bytes()) == hashes[p] for p in spec['immutable_paths'])
        assert hash_bytes((trial / 'workspace' / 'archive.json').read_bytes()) == hashes['archive.json']
        evaluation = scenarios.evaluate(trial / 'workspace', scenario)
        assert evaluation == load(trial / 'evaluation.json') and evaluation['correct'] == row['correct']
        inputs.setdefault(scenario, []).append(hashes)
        bundles.setdefault(scenario, []).append(bundle)
        entry = {'trial': row['trial'], 'scenario': scenario, 'policy': policy,
                 'replicate': replicate, **tally, 'cached_prompt_tokens': cache,
                 'uncached_prompt_tokens': tally['prompt_tokens'] - cache,
                 'model_calls': len(responses),
                 'changed_input_reads': sum(a['name'] == 'read_file' and a['path'] == spec['mutation_path'] for a in row['actions']),
                 'read_file_calls': sum(a['name'] == 'read_file' for a in row['actions'])}
        ledger.append(entry)
        for key in totals:
            totals[key] += tally[key]
        cached += cache
        calls += len(requests)
    for scenario in SCENARIOS:
        assert all(h == inputs[scenario][0] for h in inputs[scenario])
        # Timing may differ across pure checks; the factual model view must not.
        for policy in POLICIES:
            views = [guard.render(b, policy) for b in bundles[scenario]]
            assert all(v == views[0] for v in views)
    assert request_ids == list(range(1, calls + 1))
    usage = load(root / 'usage.json')
    assert totals['total_tokens'] == complete['resume_tokens'] == usage['total_tokens']
    assert calls == complete['requests'] == usage['requests']
    assert usage['budget_guard'] == protocol['budget_guard'] and usage['total_tokens'] <= protocol['budget_guard']
    groups = []
    for scenario in SCENARIOS:
        for policy in POLICIES:
            selected = sorted((r for r in rows if r['scenario'] == scenario and r['policy'] == policy), key=lambda r:r['replicate'])
            ledgers = [e for e in ledger if e['scenario'] == scenario and e['policy'] == policy]
            groups.append({'scenario': scenario, 'policy': policy, 'n': len(selected),
                'correct': sum(r['correct'] for r in selected),
                'tokens': [r['usage']['total_tokens'] for r in selected],
                'mean_tokens': statistics.mean(r['usage']['total_tokens'] for r in selected),
                'model_calls': [r['model_calls'] for r in selected],
                'changed_input_reads': [e['changed_input_reads'] for e in ledgers]})
    return {'status': 'audit_passed', 'trials': len(rows), 'requests': calls, **totals,
            'cached_prompt_tokens_included_in_total': cached,
            'uncached_prompt_tokens': totals['prompt_tokens'] - cached,
            'correct': sum(r['correct'] for r in rows), 'groups': groups, 'ledger': ledger,
            'full_history_preserved': True, 'same_evidence_across_policies': True,
            'limitations': ['three synthetic file tasks, two repeats each, one mutation per task',
                'scripted tool histories, not natural agent planning trajectories',
                'file-only static subset with caller-declared goals and watch paths',
                'token counts including cache do not establish monetary or plan quota savings']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=MAX_BUDGET)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.prepare_only and args.audit_only:
            raise ValueError('Choose prepare or audit, not both')
        if args.prepare_only:
            prepare(args.output, args.budget)
            print(json.dumps({'status': 'prepared', 'trials': 18, 'model_calls': 0}), flush=True)
        elif args.audit_only:
            print(json.dumps(analyze(args.output), ensure_ascii=False, indent=2))
        else:
            run(args.output, args.budget)
            write_json(args.output / 'audit.json', analyze(args.output))
    except Exception as error:
        print(json.dumps({'error_type': type(error).__name__, 'detail': load_config().redact(str(error))}), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
