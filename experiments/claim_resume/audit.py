"""Read-only reconstruction of the projection pilot from its wire ledgers."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.claim_resume import core, pilot, screen
from experiments.concord_migration.transport import canonical, strict_usage, _strict_json


def audit(output):
    output = Path(output).resolve()
    protocol, summary, usage = [pilot.load(output / name) for name in
                                ('protocol.json', 'summary.json', 'usage.json')]
    pilot.verify(output, protocol)
    checks, rows = 0, []

    def check(condition, label):
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(label)

    for number, entry in enumerate(protocol['order'], 1):
        folder = output / 'trials' / entry['id']
        fixture_path = output / 'fixtures' / entry['condition']
        request_rows = [_strict_json(s) for s in (folder / 'requests.jsonl').read_text().splitlines()]
        response_rows = [_strict_json(s) for s in (folder / 'responses.jsonl').read_text().splitlines()]
        check(len(request_rows) == len(response_rows) == 1, 'one actual request and response per trial')
        request, response = request_rows[0], response_rows[0]
        check(request['request_number'] == response['request_number'] == number, 'global ordering')
        payload = request['payload']
        check(hashlib.sha256(canonical(payload)).hexdigest() == request['payload_sha256'], 'request digest')
        check(len(canonical(payload)) == request['serialized_bytes'], 'request bytes')
        check(payload['messages'] == pilot.load(fixture_path / (entry['arm'] + '.json')), 'frozen messages used')
        check(payload['tools'] == [] and payload['enable_thinking'] is False
              and payload['temperature'] == 0 and payload['stream'] is False, 'matched request options')
        check(payload['model'] == protocol['model'], 'frozen model')
        raw = response['raw_response'].encode()
        check(hashlib.sha256(raw).hexdigest() == response['raw_response_sha256'], 'response digest')
        check(len(raw) == response['raw_response_bytes'], 'response bytes')
        body = _strict_json(response['raw_response'])
        check(body == response['response'], 'raw and parsed response agree')
        cached = strict_usage(body['usage'])
        fixture = pilot.load(fixture_path / 'fixture.json')
        recomputed = core.resume(fixture['workspace'], fixture['contract'], fixture['history'],
                                fixture['checkpoint'], fixture['goals'], key=screen.KEY)
        expected_values = screen.oracle(fixture['workspace'], fixture['goals'])
        check(recomputed['values'] == expected_values, 'fresh interpreter and independent oracle agree')
        expected = {'gates': expected_values, 'action': 'advance' if all(expected_values.values()) else 'collect_more'}
        check(expected == pilot.load(fixture_path / 'oracle.json'), 'frozen oracle agrees')
        choice = body['choices'][0]
        check(choice['finish_reason'] == 'stop' and not choice['message'].get('tool_calls'), 'completed direct answer')
        answer, correct = pilot.score(choice['message']['content'], expected)
        saved = pilot.load(folder / 'result.json')
        row = {**entry, 'correct': correct, 'answer': answer,
               'prompt_tokens': body['usage']['prompt_tokens'],
               'completion_tokens': body['usage']['completion_tokens'],
               'total_tokens': body['usage']['total_tokens'], 'cached_tokens': cached,
               'uncached_prompt_tokens': body['usage']['prompt_tokens'] - cached, 'requests': 1}
        check(saved == row, 'trial result recomputed from wire')
        rows.append(row)
    for condition in pilot.CONDITIONS:
        folder = output / 'fixtures' / condition
        fixture = pilot.load(folder / 'fixture.json')
        full = pilot.load(folder / (pilot.ARMS[0] + '.json'))
        projected = pilot.load(folder / (pilot.ARMS[1] + '.json'))
        check(full[:-1] == fixture['history'], 'full original archive retained')
        check(full[-1] == projected[-1], 'identical fresh evidence and task')
        check(len(full) == len(projected), 'same message sequence length')
        changed = [i for i, (a, b) in enumerate(zip(full, projected)) if a != b]
        check(changed == [3], 'only original measurement tool payload differs')
        check({k:v for k,v in full[3].items() if k != 'content'} ==
              {k:v for k,v in projected[3].items() if k != 'content'}, 'tool ID and role preserved')
        check(all(a == b for a,b in zip(full, projected) if a['role'] != 'tool'), 'all user system assistant messages preserved')
    check(rows == summary['trials'], 'summary rows match reconstructed requests')
    totals = {}
    for arm in pilot.ARMS:
        selected = [r for r in rows if r['arm'] == arm]
        totals[arm] = {k:sum(r[k] for r in selected) for k in ('correct','requests','prompt_tokens',
            'completion_tokens','total_tokens','cached_tokens','uncached_prompt_tokens')}
        totals[arm]['trials'] = len(selected)
    check(totals == summary['totals'], 'all arm aggregates agree')
    for key, field in [('reported_total_tokens','total_tokens'), ('reported_prompt_tokens','prompt_tokens'),
                       ('reported_completion_tokens','completion_tokens'), ('reported_cached_tokens','cached_tokens')]:
        check(usage[key] == sum(r[field] for r in rows), 'provider ledger ' + key)
    check(usage['attempted_requests'] == usage['responses'] == len(rows), 'complete request accounting')
    check(usage['accounting_complete'] and not usage['failed'], 'successful final accounting')
    reduction = 1 - totals[pilot.ARMS[1]]['total_tokens'] / totals[pilot.ARMS[0]]['total_tokens']
    check(reduction == summary['token_reduction_vs_goal_batch_full_history'], 'reduction arithmetic')
    return {'status': 'pass', 'checks': checks, 'requests': len(rows), 'totals': totals,
            'token_reduction': reduction, 'model_calls_for_audit': 0,
            'interpretation': 'All savings are attributable to the changed historical tool payload in this controlled screen. Validation alone has no measured advantage over the goal-matched batch.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    result = audit(args.output)
    if args.save:
        with args.save.open('xb') as handle:
            handle.write(canonical(result) + b'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
