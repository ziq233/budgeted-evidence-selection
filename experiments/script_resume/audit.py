"""Reconstruct frozen projections, artifact correctness, and unique API usage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from experiments.concord_migration.transport import canonical, _strict_json, strict_usage
from experiments.script_resume import pilot, task, workflow


def audit(output):
    output = Path(output).resolve()
    protocol = pilot.load(output / 'protocol.json')
    pilot.verify(output, protocol)
    summary, usage = pilot.load(output / 'summary.json'), pilot.load(output / 'usage.json')
    checks, rows = 0, []

    def check(value, label):
        nonlocal checks
        checks += 1
        if not value:
            raise AssertionError(label)

    for case_name in task.CONDITIONS:
        case = output / 'cases' / case_name
        history, checkpoint, evidence, expected = [pilot.load(case / (n + '.json')) for n in ('history', 'checkpoint', 'evidence', 'oracle')]
        task.verify_artifacts(case / 'after', task.oracle(case / 'after'))
        check(expected == task.oracle(case / 'after'), 'current raw-data oracle')
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / 'workspace'
            shutil.copytree(case / 'drifted', workspace)
            replayed = workflow.repair(workspace, checkpoint, history)
            task.verify_artifacts(workspace, expected)
            check(replayed['facts'] == evidence['facts'], 'independent replay artifact/input facts')
            check([(a['script'], a['action']) for a in replayed['actions']] ==
                  [(a['script'], a['action']) for a in evidence['actions']], 'replay actions')
            check(replayed['cost'] == evidence['cost'], 'parent verification cost reproduced')
        for arm in task.ARMS:
            projected, _ = workflow.project(history, checkpoint, evidence, arm)
            saved = pilot.load(case / (arm + '.json'))
            check(projected == saved[:-1], 'projection reconstructed from observed bindings')
            check(all(a == b for a, b in zip(history, projected) if a['role'] != 'tool'), 'all original user/assistant constraints retained')
        check(pilot.load(case / 'ordinary_clear.json') == pilot.load(case / 'evidence_clear.json'), 'ordinary and automatic inputs are exactly equal')
    for number, entry in enumerate(protocol['order'], 1):
        folder = output / 'trials' / entry['id']
        requests = [_strict_json(line) for line in (folder / 'requests.jsonl').read_text().splitlines()]
        responses = [_strict_json(line) for line in (folder / 'responses.jsonl').read_text().splitlines()]
        check(len(requests) == len(responses) == 1, 'one real call per unique measurement')
        request, response = requests[0], responses[0]
        check(request['request_number'] == response['request_number'] == number, 'unique call ordering')
        payload = request['payload']
        check(hashlib.sha256(canonical(payload)).hexdigest() == request['payload_sha256'], 'wire request hash')
        check(len(canonical(payload)) == request['serialized_bytes'], 'wire request bytes')
        check(payload['tools'] == [] and payload['model'] == protocol['model']
              and payload['temperature'] == 0 and payload['stream'] is False and payload['enable_thinking'] is False, 'matched model settings')
        for arm in entry['equivalent_arms']:
            messages = pilot.load(output / 'cases' / entry['condition'] / (arm + '.json'))
            check(payload['messages'] == messages, 'shared arms use the exact transmitted input')
            check(workflow.digest(messages) == entry['messages_sha256'], 'shared message digest')
        raw = response['raw_response'].encode()
        check(hashlib.sha256(raw).hexdigest() == response['raw_response_sha256'], 'wire response hash')
        check(len(raw) == response['raw_response_bytes'], 'wire response bytes')
        body = _strict_json(response['raw_response'])
        check(body == response['response'], 'raw and parsed response agree')
        cached = strict_usage(body['usage'])
        choice = body['choices'][0]
        check(choice['finish_reason'] == 'stop' and not choice['message'].get('tool_calls'), 'completed final report')
        answer, correct = pilot.score(choice['message']['content'], pilot.load(output / 'cases' / entry['condition'] / 'oracle.json'))
        row = {**entry, 'correct': correct, 'answer': answer, 'requests': 1,
               'prompt_tokens': body['usage']['prompt_tokens'], 'completion_tokens': body['usage']['completion_tokens'],
               'total_tokens': body['usage']['total_tokens'], 'cached_tokens': cached,
               'uncached_prompt_tokens': body['usage']['prompt_tokens'] - cached}
        check(row == pilot.load(folder / 'result.json'), 'saved result recomputed from response')
        rows.append(row)
    check(rows == summary['trials'], 'summary matches unique responses')
    totals = pilot.aggregate(rows)
    check(totals == summary['arm_views'], 'shared arm views reconstructed')
    check(sum(row['total_tokens'] for row in rows) == summary['reported_total_tokens'] == usage['reported_total_tokens'], 'unique token accounting, no duplicate aliases')
    for ledger, row_key in [('reported_prompt_tokens', 'prompt_tokens'), ('reported_completion_tokens', 'completion_tokens'), ('reported_cached_tokens', 'cached_tokens')]:
        check(usage[ledger] == sum(row[row_key] for row in rows), 'provider ledger ' + ledger)
    check(usage['attempted_requests'] == usage['responses'] == summary['actual_requests'] == len(rows), 'complete request accounting')
    check(usage['accounting_complete'] and not usage['failed'], 'no swallowed failures')
    check(sum(len(row['equivalent_arms']) for row in rows) == summary['logical_trials'] == protocol['logical_trials'], 'shared views distinguished from actual calls')
    reduction = 1 - totals['ordinary_clear']['total_tokens'] / totals['full']['total_tokens']
    check(reduction == summary['ordinary_vs_full_total_reduction'], 'ordinary versus full arithmetic')
    check(summary['evidence_vs_ordinary_total_reduction'] == 0, 'no fabricated gain over identical ordinary clearing')
    return {'status': 'pass', 'checks': checks, 'actual_requests': len(rows),
            'reported_total_tokens': usage['reported_total_tokens'], 'all_actual_answers_correct': all(row['correct'] for row in rows),
            'ordinary_vs_full_total_reduction': reduction, 'evidence_vs_ordinary_total_reduction': 0,
            'model_calls_for_audit': 0,
            'interpretation': 'The two clearing policies yield identical inputs on this task and share measurements. No additional token advantage over ordinary clearing.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--save')
    args = parser.parse_args()
    result = audit(args.output)
    if args.save:
        with Path(args.save).open('xb') as handle:
            handle.write(canonical(result) + b'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
