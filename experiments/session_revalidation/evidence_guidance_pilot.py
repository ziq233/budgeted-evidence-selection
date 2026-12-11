"""Four-trial exploratory follow-up after the frozen negative evidence pilot.

Both arms receive identical explicit guidance to reuse verified text. This is
an adaptive follow-up, not a preregistered confirmation or a cross-batch trial.
"""
import argparse
import json
from pathlib import Path
import random
import shutil
import statistics
import sys

from agentip.config import load_config
from agentip.model import assistant_message
from experiments.session_revalidation import evidence_pilot as first_stage
from experiments.session_revalidation.evidence_pilot import (
    CONTENT_LIMIT, CONTENT_PREFIX, POLICIES, PROJECT, StrictBudgetClient,
    _audit_evidence, evidence, strict_usage,
)
from experiments.session_revalidation.live_pilot import (
    RecordedTools, RESUME, hash_bytes, message_hash, run_segment, write_json,
)
from experiments.session_revalidation.refresh_controls import SHARED, messages_for as base_messages_for
from experiments.session_revalidation.research_task import SCRIPTS, evaluate
from experiments.session_revalidation.warning_ablation import (
    IMMUTABLE, load, tree_hashes, trial_name, validate_seed,
)


CONDITIONS = ('calibration_changed',)
REPLICATES = 2
ORDER_SEED = 101113
TOTAL_CAP = 550_000
DEFAULT_PARENT = PROJECT / 'runs/session-revalidation-evidence-live-20261011'
GUIDANCE = ('对于上方程序已提供并核验的当前文件完整正文，直接使用，不要仅为再次确认同一正文而重复读取。'
            '未提供的内容仍按原任务需要获取；完成计算并核对最终产物。')
CODE_FILES = (*first_stage.CODE_FILES, 'experiments/session_revalidation/evidence_guidance_pilot.py')


def _code_hashes():
    return {p: hash_bytes((PROJECT / p).read_bytes()) for p in CODE_FILES}


def messages_for(prefix, check):
    messages = base_messages_for(prefix, check)
    messages[-1]['content'] += '\n' + GUIDANCE
    return messages


def _order():
    rng, ordering = random.Random(ORDER_SEED), []
    for replicate in range(1, REPLICATES + 1):
        policies = list(POLICIES)
        rng.shuffle(policies)
        ordering.extend([CONDITIONS[0], policy, replicate] for policy in policies)
    return ordering


def _parent_information(parent):
    audit = first_stage.analyze(parent)
    if audit['resume_tokens'] != 319148 or audit['trials'] != 12:
        raise ValueError('Follow-up requires the specified completed first-stage batch')
    changed = {r['policy']: r for r in audit['groups'] if r['condition'] == 'calibration_changed'}
    if not all(r['correct'] == r['n'] for r in audit['groups']):
        raise ValueError('First-stage correctness differs from the motivating result')
    if changed['notice_content']['mean_tokens'] <= changed['notice']['mean_tokens']:
        raise ValueError('First-stage outcome differs from the declared negative result')
    if not all(e['first_tool_reads_changed_file'] for e in audit['ledger']
               if e['condition'] == 'calibration_changed'):
        raise ValueError('First-stage read behavior differs from the motivating result')
    return {'resume_tokens': audit['resume_tokens'], 'trials': audit['trials'],
            'changed_mean_tokens': {p: changed[p]['mean_tokens'] for p in POLICIES},
            'changed_all_first_tools_reread_changed_file': True,
            'decision': 'After observing the negative first-stage result, test identical explicit reuse guidance in both arms; retain all prior outcomes',
            'sha256': tree_hashes(parent)}


def _manifest(root, protocol):
    files = ['protocol.json', 'seed_summary.json', 'source_seed_sha256.json']
    files += [trial_name(*entry) + '/' + name for entry in protocol['order']
              for name in ('initial_messages.json', 'check.json', 'initial_workspace_sha256.json')]
    return {name: hash_bytes((root / name).read_bytes()) for name in files}


def prepare(source, root, budget=200_000, parent_run=DEFAULT_PARENT):
    source, root, parent_run = map(lambda p: Path(p).resolve(), (source, root, parent_run))
    if type(budget) is not int or budget <= 0:
        raise ValueError('Budget must be a positive integer')
    seed, summary = validate_seed(source)
    parent = _parent_information(parent_run)
    if parent['resume_tokens'] + budget > TOTAL_CAP:
        raise ValueError('Follow-up budget exceeds the combined batch cap')
    parent_protocol = load(parent_run / 'protocol.json')
    original = tree_hashes(source / 'seed')
    root.mkdir(parents=True, exist_ok=False)
    client = StrictBudgetClient(root, budget)
    active = None
    try:
        if (client.config.model != load(source / 'protocol.json')['model'] or
                client.config.model != parent_protocol['model'] or
                client.config.base_url != parent_protocol['base_url']):
            raise ValueError('Model or endpoint differs from the frozen source and first stage')
        protocol = {
            'question': 'After the negative first-stage result, does shared explicit reuse guidance allow changed-content evidence to save tokens?',
            'design': 'Exploratory adaptive follow-up selected after reading first-stage outcomes; not confirmatory',
            'source_run': str(source), 'parent_run': str(parent_run), 'parent_result': parent,
            'prefix_sha256': summary['messages_sha256'],
            'model': client.config.model, 'base_url': client.config.base_url,
            'enable_thinking': False, 'temperature': 0, 'max_response_tokens': 1600,
            'window': first_stage.WINDOW, 'policies': list(POLICIES), 'conditions': list(CONDITIONS),
            'replicates': REPLICATES, 'order': _order(), 'order_seed': ORDER_SEED,
            'order_method': 'Randomize arms within replicate blocks; block order is 1 then 2',
            'shared_instruction': SHARED, 'neutral_resume': RESUME, 'shared_guidance': GUIDANCE,
            'content_prefix': CONTENT_PREFIX, 'content_limit_bytes': CONTENT_LIMIT,
            'resume_max_rounds': 24, 'budget_guard': budget, 'combined_budget_cap': TOTAL_CAP,
            'source_preparation_usage_not_charged_again': summary['usage'],
            'source_recording_bytes': summary['recording_bytes'],
            'primary_metrics': ['independent correctness', 'provider full-history input plus output tokens'],
            'comparison': 'Within this batch only; same detector, collector, and guidance; exact current body visibility is the only message difference',
            'failure_policy': 'Preserve all failures and halt; no retries, repair, alternate endpoint, or exclusion',
            'code_sha256': _code_hashes(),
        }
        write_json(root / 'protocol.json', protocol)
        shutil.copytree(source / 'seed', root / 'seed')
        write_json(root / 'seed_summary.json', summary)
        write_json(root / 'source_seed_sha256.json', original)
        calibration = load(root / 'seed/workspace/calibration.json')
        if calibration['scale'] != 1.0:
            raise ValueError('Source calibration scale is not 1.0')
        for condition, policy, replicate in protocol['order']:
            active = trial_name(condition, policy, replicate)
            trial, workspace = root / active, root / active / 'workspace'
            trial.mkdir()
            shutil.copytree(root / 'seed/workspace', workspace)
            (workspace / 'calibration.json').write_text(json.dumps(dict(calibration, scale=2.0)))
            initial = tree_hashes(workspace)
            write_json(trial / 'initial_workspace_sha256.json', initial)
            check = evidence(workspace, root / 'seed/observations.sqlite3', policy)
            assert tree_hashes(workspace) == initial
            write_json(trial / 'check.json', check)
            messages = messages_for(seed['messages'], check)
            assert messages[:-1] == seed['messages']
            write_json(trial / 'initial_messages.json', messages)
        assert tree_hashes(root / 'seed') == tree_hashes(source / 'seed') == original
        assert tree_hashes(parent_run) == parent['sha256']
        write_json(root / 'prepared.json', {'status': 'prepared', 'model_calls': 0, 'trials': 4,
                   'manifest_sha256': _manifest(root, protocol)})
        return protocol
    except Exception as error:
        write_json(root / 'failure.json', {'phase': 'prepare', 'trial': active,
                   'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
                   'attempted_requests': client.calls, 'reported_tokens': client.used})
        raise


def run(source, root, budget=200_000, parent_run=DEFAULT_PARENT):
    source, root, parent_run = map(lambda p: Path(p).resolve(), (source, root, parent_run))
    if not root.exists():
        prepare(source, root, budget, parent_run)
    protocol = load(root / 'protocol.json')
    assert load(root / 'prepared.json')['manifest_sha256'] == _manifest(root, protocol)
    if (protocol['source_run'] != str(source) or protocol['parent_run'] != str(parent_run)
            or protocol['budget_guard'] != budget):
        raise ValueError('Arguments differ from frozen preparation')
    if protocol['code_sha256'] != _code_hashes():
        raise ValueError('Code changed after preparation')
    if any((root / name).exists() for name in ('usage.json', 'results.json', 'failure.json', 'completion.json')):
        raise FileExistsError('Prepared run already attempted; no retry or automatic resume')
    if any((root / trial_name(*entry) / name).exists() for entry in protocol['order']
           for name in ('requests.jsonl', 'responses.jsonl')):
        raise FileExistsError('Prepared run contains prior API attempts')
    assert tree_hashes(parent_run) == protocol['parent_result']['sha256']
    seed, summary = validate_seed(root)
    assert tree_hashes(source / 'seed') == load(root / 'source_seed_sha256.json')
    client, rows, active = StrictBudgetClient(root, budget), [], None
    try:
        if client.config.model != protocol['model'] or client.config.base_url != protocol['base_url']:
            raise ValueError('Model or endpoint differs from prepared configuration')
        scripts = {p: summary['workspace_sha256'][p] for p in SCRIPTS}
        for condition, policy, replicate in protocol['order']:
            active = trial_name(condition, policy, replicate)
            trial, workspace = root / active, root / active / 'workspace'
            initial = load(trial / 'initial_workspace_sha256.json')
            assert tree_hashes(workspace) == initial
            check = load(trial / 'check.json')
            finished = run_segment(trial, load(trial / 'initial_messages.json'),
                                   RecordedTools(workspace, scripts, starting_seq=len(seed['tool_calls'])),
                                   client, protocol['resume_max_rounds'])
            evaluation = evaluate(workspace)
            write_json(trial / 'evaluation.json', evaluation)
            assert all(hash_bytes((workspace / p).read_bytes()) == initial[p] for p in IMMUTABLE)
            actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']}
                       for c in finished['tool_calls']]
            row = {'trial': active, 'condition': condition, 'policy': policy, 'replicate': replicate,
                   'correct': evaluation['correct'], 'status': finished['status'], 'usage': finished['usage'],
                   'model_calls': finished['model_calls'], 'tool_calls': len(actions), 'actions': actions,
                   'checked_files': check['checked_files'], 'checker_read_bytes': check['read_bytes'],
                   'checker_elapsed_ms': check['elapsed_ms'], 'content_bytes': check['content_bytes'],
                   'evidence_chars': len(check['notice'])}
            rows.append(row)
            write_json(root / 'results.json', rows)
            print(json.dumps({'trial_complete': active, 'correct': row['correct'],
                              'resume_tokens': row['usage']['total_tokens']}), flush=True)
        assert tree_hashes(root / 'seed') == tree_hashes(source / 'seed') == load(root / 'source_seed_sha256.json')
        assert tree_hashes(parent_run) == protocol['parent_result']['sha256']
        write_json(root / 'completion.json', {'status': 'completed', 'trials': len(rows),
                   'requests': client.calls, 'resume_tokens': client.used,
                   'combined_resume_tokens': protocol['parent_result']['resume_tokens'] + client.used,
                   'seed_preserved': True, 'parent_preserved': True})
    except Exception as error:
        write_json(root / 'failure.json', {'phase': 'run', 'trial': active, 'completed_trials': len(rows),
                   'error_type': type(error).__name__, 'error': client.config.redact(str(error)),
                   'attempted_requests': client.calls, 'reported_tokens': client.used})
        raise


def analyze(root):
    root = Path(root).resolve()
    protocol, completion, rows = load(root / 'protocol.json'), load(root / 'completion.json'), load(root / 'results.json')
    prepared = load(root / 'prepared.json')
    assert prepared['manifest_sha256'] == _manifest(root, protocol)
    assert prepared['status'] == 'prepared' and prepared['model_calls'] == 0
    assert protocol['code_sha256'] == _code_hashes()
    assert protocol['order'] == _order() and protocol['order_seed'] == ORDER_SEED
    assert protocol['policies'] == list(POLICIES) and protocol['conditions'] == list(CONDITIONS)
    assert protocol['replicates'] == REPLICATES
    assert protocol['shared_guidance'] == GUIDANCE and protocol['shared_instruction'] == SHARED
    assert protocol['neutral_resume'] == RESUME and protocol['content_prefix'] == CONTENT_PREFIX
    assert protocol['content_limit_bytes'] == CONTENT_LIMIT
    assert _parent_information(Path(protocol['parent_run'])) == protocol['parent_result']
    assert protocol['parent_result']['resume_tokens'] + protocol['budget_guard'] <= TOTAL_CAP
    seed, summary = validate_seed(root)
    assert tree_hashes(root / 'seed') == tree_hashes(Path(protocol['source_run']) / 'seed') == load(root / 'source_seed_sha256.json')
    assert message_hash(seed['messages']) == protocol['prefix_sha256']
    assert completion['status'] == 'completed'
    assert len(rows) == completion['trials'] == prepared['trials'] == 4
    assert [r['trial'] for r in rows] == [trial_name(*entry) for entry in protocol['order']]
    ledger, checks, initial_hashes, request_ids = [], {}, [], []
    prompt = output = cached = calls = 0
    for row, entry in zip(rows, protocol['order']):
        assert [row['condition'], row['policy'], row['replicate']] == entry
        trial = root / row['trial']
        initial, state, check = load(trial / 'initial_messages.json'), load(trial / 'state.json'), load(trial / 'check.json')
        assert initial == messages_for(seed['messages'], check)
        assert initial[:-1] == seed['messages'] and state['messages'][:len(initial)] == initial
        assert state['status'] == row['status'] == 'finished'
        responses = [json.loads(x) for x in (trial / 'responses.jsonl').read_text().splitlines()]
        requests = [json.loads(x) for x in (trial / 'requests.jsonl').read_text().splitlines()]
        assert len(responses) == len(requests) == row['model_calls'] == state['model_calls']
        tally, cursor, cached_here = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}, len(initial), 0
        for request, response in zip(requests, responses):
            body = response['response']
            cached_here += strict_usage(body['usage'])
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
        actual_calls = [c for m in state['messages'][len(initial):] if m['role'] == 'assistant'
                        for c in m.get('tool_calls', [])]
        assert actual_calls == state['tool_calls']
        actions = [{'name': c['function']['name'], 'path': json.loads(c['function']['arguments'])['path']}
                   for c in actual_calls]
        assert actions == row['actions'] and len(actions) == row['tool_calls']
        hashes = load(trial / 'initial_workspace_sha256.json')
        initial_hashes.append(hashes)
        assert all(hash_bytes((trial / 'workspace' / p).read_bytes()) == hashes[p] for p in IMMUTABLE)
        evaluation = evaluate(trial / 'workspace')
        assert evaluation == load(trial / 'evaluation.json') and evaluation['correct'] == row['correct']
        _audit_evidence(check, hashes, row['policy'])
        assert check['changed_paths'] == ['calibration.json']
        assert row['checked_files'] == check['checked_files'] == len(check['selected_paths'])
        assert row['checker_read_bytes'] == check['read_bytes']
        assert row['checker_elapsed_ms'] == check['elapsed_ms']
        assert row['content_bytes'] == check['content_bytes'] and row['evidence_chars'] == len(check['notice'])
        checks[(row['policy'], row['replicate'])] = check
        reads = [a for a in actions if a['name'] == 'read_file' and a['path'] in check['changed_paths']]
        first = actions[0] if actions else None
        ledger.append({'trial': row['trial'], 'policy': row['policy'], 'replicate': row['replicate'],
                       **tally, 'cached_prompt_tokens': cached_here,
                       'uncached_prompt_tokens': tally['prompt_tokens'] - cached_here,
                       'model_calls': len(responses), 'first_tool': first,
                       'first_request_prompt_tokens': responses[0]['response']['usage']['prompt_tokens'],
                       'first_tool_reads_changed_file': bool(first and first in reads),
                       'changed_file_read_calls': len(reads), 'local_evidence_read_bytes': check['read_bytes']})
        prompt += tally['prompt_tokens']; output += tally['completion_tokens']
        cached += cached_here; calls += len(responses)
    assert all(h == initial_hashes[0] for h in initial_hashes)
    source_hashes = summary['workspace_sha256']
    assert set(source_hashes) == set(initial_hashes[0])
    differences = sorted(p for p in source_hashes if source_hashes[p] != initial_hashes[0][p])
    assert differences == ['calibration.json']
    calibration = load(root / 'seed/workspace/calibration.json')
    assert calibration['scale'] == 1.0
    expected = dict(calibration, scale=2.0)
    assert initial_hashes[0]['calibration.json'] == hash_bytes(json.dumps(expected).encode())
    assert all(json.loads(c['changed_content']['calibration.json']) == expected for c in checks.values())
    assert request_ids == list(range(1, calls + 1))
    usage = load(root / 'usage.json')
    assert prompt + output == completion['resume_tokens'] == usage['total_tokens']
    assert calls == completion['requests'] == usage['requests']
    assert usage['budget_guard'] == protocol['budget_guard']
    assert completion['combined_resume_tokens'] == protocol['parent_result']['resume_tokens'] + prompt + output <= TOTAL_CAP
    pairs, groups = [], []
    for replicate in range(1, REPLICATES + 1):
        a, b = (checks[(p, replicate)] for p in POLICIES)
        for field in set(a) - {'policy', 'notice', 'elapsed_ms'}:
            assert a[field] == b[field]
        pair = {r['policy']: r for r in rows if r['replicate'] == replicate}
        baseline, candidate = pair['notice'], pair['notice_content']
        both = baseline['correct'] and candidate['correct']
        pairs.append({'condition': CONDITIONS[0], 'replicate': replicate, 'both_correct': both,
                      'content_minus_notice_tokens': candidate['usage']['total_tokens'] - baseline['usage']['total_tokens'],
                      'saving_fraction_if_both_correct': 1 - candidate['usage']['total_tokens'] / baseline['usage']['total_tokens'] if both else None})
    for policy in POLICIES:
        group = sorted([r for r in rows if r['policy'] == policy], key=lambda r: r['replicate'])
        entries = sorted([e for e in ledger if e['policy'] == policy], key=lambda e: e['replicate'])
        assert len(group) == REPLICATES
        groups.append({'condition': CONDITIONS[0], 'policy': policy, 'n': len(group),
                       'correct': sum(r['correct'] for r in group),
                       'tokens': [r['usage']['total_tokens'] for r in group],
                       'mean_tokens': statistics.mean(r['usage']['total_tokens'] for r in group),
                       'mean_prompt_tokens': statistics.mean(r['usage']['prompt_tokens'] for r in group),
                       'mean_completion_tokens': statistics.mean(r['usage']['completion_tokens'] for r in group),
                       'cached_prompt_tokens': sum(e['cached_prompt_tokens'] for e in entries),
                       'uncached_prompt_tokens': sum(e['uncached_prompt_tokens'] for e in entries),
                       'model_calls': [r['model_calls'] for r in group],
                       'changed_file_read_calls': [e['changed_file_read_calls'] for e in entries]})
    return {'status': 'audit_passed', 'design': protocol['design'], 'trials': 4, 'requests': calls,
            'resume_tokens': prompt + output, 'prompt_tokens': prompt, 'completion_tokens': output,
            'cached_prompt_tokens_included_in_total': cached, 'uncached_prompt_tokens': prompt - cached,
            'parent_tokens_not_charged_again': protocol['parent_result']['resume_tokens'],
            'combined_resume_tokens': completion['combined_resume_tokens'],
            'groups': groups, 'paired_comparisons': pairs, 'ledger': ledger,
            'same_prefix': True, 'shared_guidance_identical': True, 'parent_preserved': True,
            'all_trial_inputs_fixed_before_first_request': True, 'only_mutated_input': differences,
            'limitations': ['adaptive exploratory follow-up after inspecting the negative first stage',
                            'two repeats of one frozen synthetic task, not independent tasks',
                            'guidance differs across batches; causal comparisons stay within this four-trial batch',
                            'cached input included; provider token usage is not a monetary bill']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent-run', type=Path, default=DEFAULT_PARENT)
    parser.add_argument('--budget', type=int, default=200_000)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.prepare_only:
            prepare(args.source, args.output, args.budget, args.parent_run)
            print(json.dumps({'status': 'prepared', 'trials': 4, 'model_calls': 0}), flush=True)
        else:
            run(args.source, args.output, args.budget, args.parent_run)
            write_json(args.output / 'audit.json', analyze(args.output))
    except Exception as error:
        print(json.dumps({'error_type': type(error).__name__, 'detail': load_config().redact(str(error))}), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
