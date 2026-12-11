"""Independent wire accounting and flat-index replay of a frozen projection run."""
import argparse
import json
from pathlib import Path

from agentip.config import load_config
from experiments.concord_migration.transport import canonical, strict_usage
from experiments.tree_projection import (
    ARMS, ROOT, OLD, check, read, seed_context, step_operation, messages, sha,
)
from experiments.tree_repair_audit import run as audit_previous


def run(folder):
    config = load_config(); protocol = read(folder/'protocol.json')
    check(folder, protocol, config)
    previous = audit_previous(OLD)
    assert previous['preparation_tokens'] == protocol['historical_preparation']['total_tokens']
    for name, expected in protocol['code_sha256'].items():
        assert sha((folder/'code_snapshot'/name).read_bytes()) == expected
    summary, ledger = read(folder/'summary.json'), read(folder/'usage.json')
    cases = {c['id']: c for c in read(folder/'fixtures.json')}
    sums = dict.fromkeys(['prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens'], 0)
    ids, returned_models, failures, breakdown = [], set(), [], []
    for case in cases.values():
        for arm in ARMS:
            state = seed_context(case)
            cumulative = 0
            for step in case['steps']:
                trial = folder/'trials'/case['id']/arm/step['id']
                result = read(trial/'result.json')
                assert result == next(r for r in summary['results'] if
                    (r['case'], r['arm'], r['step']) == (case['id'], arm, step['id']))
                requests = [json.loads(x) for x in (trial/'requests.jsonl').read_text().splitlines()]
                responses = [json.loads(x) for x in (trial/'responses.jsonl').read_text().splitlines()]
                assert len(requests) == len(responses) == result['usage']['requests']
                subtotal, repair = dict.fromkeys(sums, 0), dict.fromkeys(sums, 0)
                for i, (req, resp) in enumerate(zip(requests, responses)):
                    payload = canonical(req['payload'])
                    assert sha(payload) == req['payload_sha256']
                    assert req['serialized_bytes'] == len(payload)
                    assert req['payload']['tools'] == [] and req['payload']['model'] == protocol['model']
                    assert config.api_key.encode() not in payload
                    assert req['request_number'] == resp['request_number']
                    assert json.loads(resp['raw_response']) == resp['response']
                    assert sha(resp['raw_response'].encode()) == resp['raw_response_sha256']
                    body = resp['response']; returned_models.add(body['model'])
                    cached = strict_usage(body['usage'])
                    ids.append(req['request_number'])
                    for key in sums:
                        value = cached if key == 'cached_tokens' else body['usage'][key]
                        sums[key] += value; subtotal[key] += value
                        if i < len(requests)-1:
                            repair[key] += value
                for key in sums:
                    assert subtotal[key] == result['usage'][key]
                    assert repair[key] == result['repair_usage'][key]
                    assert subtotal[key]-repair[key] == result['final_usage'][key]
                cursor = 0
                def replay(spec, inputs):
                    nonlocal cursor
                    event = result['events'][cursor]
                    prompt = messages(spec, inputs)
                    assert prompt == requests[cursor]['payload']['messages']
                    assert event['message_sha256'] == sha(canonical(prompt))
                    assert event['dependencies'] == {x['id']: x['version'] for x in inputs}
                    assert event['text'] == responses[cursor]['response']['choices'][0]['message']['content']
                    cursor += 1
                    return event['text']
                operation = step_operation(case, step, arm, state, replay, 'flat')
                assert cursor == len(result['events']) == len(requests)-1
                assert operation['messages'] == requests[-1]['payload']['messages']
                assert state.records == result['records']
                for key in ['repaired', 'evidence_ids', 'evidence_bytes', 'stale_nodes']:
                    assert operation[key] == result['operation'][key]
                for update, original in zip(operation['updates'], result['operation']['updates']):
                    assert update['affected_derived'] == original['affected_derived']
                    assert update['changed_sources'] == original['changed_sources']
                answer = responses[-1]['response']['choices'][0]['message']['content']
                assert answer == result['answer']
                correct = answer.strip().casefold() == step['expected'].casefold()
                assert correct == result['correct']
                assert result['flat_tree_same_messages']
                if not correct:
                    failures.append({'case': case['id'], 'arm': arm, 'step': step['id'],
                                     'answer': answer, 'expected': step['expected'],
                                     'evidence': operation['evidence_ids']})
                cumulative += result['usage']['total_tokens']
                breakdown.append({'case': case['id'], 'arm': arm, 'step': step['id'],
                    'contract_query': step['contract_query'], 'correct': correct,
                    'tokens': result['usage']['total_tokens'], 'cumulative_tokens': cumulative,
                    'repair_tokens': result['repair_usage']['total_tokens'],
                    'final_tokens': result['final_usage']['total_tokens']})
    assert sorted(ids) == list(range(1, len(ids)+1))
    assert len(ids) == ledger['attempted_requests'] == ledger['responses']
    assert ledger['accounting_complete'] and not ledger['failed']
    for key in sums:
        assert sums[key] == ledger['reported_'+key]
    assert len(summary['results']) == len(cases)*len(ARMS)*6
    arms = {}
    for arm in ARMS:
        selected = [r for r in summary['results'] if r['arm']==arm]
        row = summary['arms'][arm]
        for key in sums:
            assert sum(r['usage'][key] for r in selected) == row[key]
        assert sum(r['correct'] for r in selected) == row['correct']
        arms[arm] = {**row,
            'repair_tokens': sum(r['repair_usage']['total_tokens'] for r in selected),
            'final_tokens': sum(r['final_usage']['total_tokens'] for r in selected),
            'per_case': {case: {'correct': sum(r['correct'] for r in selected if r['case']==case),
                'tokens': sum(r['usage']['total_tokens'] for r in selected if r['case']==case)} for case in cases}}
    direct = arms['direct_project']['total_tokens']
    comparisons = {arm: {'direct_resume_change_percent': 100*(direct/row['total_tokens']-1),
        'direct_shared_lifecycle_change_percent': 100*((direct+7435)/(row['total_tokens']+7435)-1)}
        for arm, row in arms.items() if arm != 'direct_project'}
    return {'status': 'passed', 'requests': len(ids), 'answers': len(summary['results']),
        'usage': sums, 'returned_models': sorted(returned_models),
        'historical_preparation_tokens': previous['preparation_tokens'],
        'previous_run_audit': previous['status'], 'code_files': len(protocol['code_sha256']),
        'history_files': len(protocol['history_sha256']), 'upstream': previous['upstream'],
        'flat_replayed_answer_prompts': len(summary['results']),
        'arms': arms, 'comparisons': comparisons, 'answer_failures': failures, 'breakdown': breakdown}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path); args = parser.parse_args()
    result = run(args.run.resolve())
    with args.output.open('x') as handle: json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != 'breakdown'}, ensure_ascii=False))
