"""Reconstruct evidence projections and actual wire accounting without API calls."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

from experiments.concord_migration.transport import canonical, _strict_json, strict_usage
from experiments.script_resume import task, workflow
from experiments.temporal_resume import pilot, screen, selector


def audit_screen(output):
    output = Path(output).resolve()
    pilot.verify_screen(output)
    summary = screen.load(output / 'summary.json')
    checks, rows = 0, []

    def check(ok, name):
        nonlocal checks
        checks += 1
        if not ok:
            raise AssertionError(name)

    for condition in screen.CONDITIONS:
        folder = output / 'workspaces' / condition
        state = {name: screen.load(folder / (name + '.json')) for name in
                 ['history', 'checkpoint', 'anchors', 'evidence', 'current', 'direct_receipts', 'historical_reference']}
        expected_sales = task.oracle(folder / 'after')
        task.verify_artifacts(folder / 'after', expected_sales)
        check(state['current']['summary.json'] == {k: v for k, v in expected_sales.items() if k != 'report_exists'}, 'raw sales oracle')
        for name, receipt in state['direct_receipts'].items():
            check(workflow.fingerprint(folder / 'after' / name) == receipt, 'direct source receipt')
            check(screen.load(folder / 'after' / name) == state['current'][name], 'direct current value')
        with tempfile.TemporaryDirectory() as temporary:
            replay = Path(temporary) / 'replay'
            shutil.copytree(folder / 'drifted', replay)
            repaired = workflow.repair(replay, state['checkpoint'], state['history'])
            task.verify_artifacts(replay, expected_sales)
            check(repaired['facts'] == state['evidence']['facts'], 'independent script replay facts')
            check(repaired['cost'] == state['evidence']['cost'], 'independent script replay cost')
        for query in screen.QUERIES:
            case = output / 'cases' / (condition + '__' + query)
            required, _, expected, _ = screen.contract(query, state)
            check(screen.load(case / 'oracle.json') == expected, 'answer oracle')
            metrics = {}
            h, c, a = state['history'], state['checkpoint'], state['anchors']
            for arm in screen.ARMS:
                if arm in ['full', 'ordinary_clear', 'evidence_clear']:
                    projected = workflow.project(h, c, state['evidence'], arm)[0]
                elif arm == 'temporal_fields':
                    projected, chosen = selector.project(h, c, a, required, screen.MAX_VIEW_BYTES)
                    check(chosen == screen.load(case / 'selection.json'), 'saved selector choices')
                else:
                    projected = selector.retrieval_baseline(h, c, a, required, fields=arm == 'field_retrieval')
                saved = screen.load(case / (arm + '.json'))
                check(saved[:-1] == projected, 'reconstructed historical projection')
                check(saved[-1] == screen.load(case / 'full.json')[-1], 'identical final instruction and current evidence')
                metrics[arm] = {**screen.check_coverage(projected, state, required),
                                'serialized_message_bytes': len(canonical(saved)), 'messages_sha256': workflow.digest(saved)}
            check(metrics == screen.load(case / 'metrics.json'), 'coverage and bytes recomputed')
            check(metrics['field_retrieval']['messages_sha256'] == metrics['temporal_fields']['messages_sha256'], 'strong comparator identical')
            rows.append({'condition': condition, 'query': query, 'arms': metrics, 'strong_baseline_identical': True})
    check(rows == summary['cases'], 'screen summary cases')
    totals = {arm: {'complete_evidence_cases': sum(r['arms'][arm]['complete'] for r in rows),
                    'total_cases': len(rows),
                    'serialized_message_bytes': sum(r['arms'][arm]['serialized_message_bytes'] for r in rows)} for arm in screen.ARMS}
    check(totals == summary['arm_totals'], 'screen totals')
    return {'status': 'pass', 'checks': checks, 'model_calls': 0, 'cases': len(rows), 'arm_totals': totals}


def audit_pilot(output):
    output = Path(output).resolve()
    protocol = screen.load(output / 'protocol.json')
    pilot.verify(output, protocol)
    result = audit_screen(protocol['screen_path'])
    checks, rows = result['checks'], []

    def check(ok, name):
        nonlocal checks
        checks += 1
        if not ok:
            raise AssertionError(name)

    for number, entry in enumerate(protocol['order'], 1):
        folder = output / 'trials' / entry['id']
        request_lines = (folder / 'requests.jsonl').read_text().splitlines()
        response_lines = (folder / 'responses.jsonl').read_text().splitlines()
        check(len(request_lines) == len(response_lines) == 1, 'unique actual request')
        request, response = _strict_json(request_lines[0]), _strict_json(response_lines[0])
        payload = request['payload']
        check(hashlib.sha256(canonical(payload)).hexdigest() == request['payload_sha256'], 'wire payload hash')
        check(len(canonical(payload)) == request['serialized_bytes'], 'wire payload bytes')
        check(request['request_number'] == response['request_number'] == number, 'request numbering')
        check(payload['tools'] == [] and payload['model'] == protocol['model'] and payload['temperature'] == 0
              and payload['stream'] is False and payload['enable_thinking'] is False
              and payload['max_tokens'] == protocol['max_response_tokens'], 'matched settings')
        for arm in entry['equivalent_arms']:
            check(payload['messages'] == screen.load(output / 'cases' / entry['query'] / (arm + '.json')), 'wire messages match arm')
        check(workflow.digest(payload['messages']) == entry['messages_sha256'], 'message hash')
        raw = response['raw_response'].encode()
        check(hashlib.sha256(raw).hexdigest() == response['raw_response_sha256'], 'response hash')
        check(len(raw) == response['raw_response_bytes'], 'response bytes')
        body = _strict_json(response['raw_response'])
        check(body == response['response'], 'parsed response')
        cached = strict_usage(body['usage'])
        choice = body['choices'][0]
        check(choice['finish_reason'] == 'stop' and not choice['message'].get('tool_calls'), 'complete response')
        answer, correct = pilot.score(choice['message']['content'], screen.load(output / 'cases' / entry['query'] / 'oracle.json'))
        row = {**entry, 'answer': answer, 'correct': correct, 'requests': 1,
               'prompt_tokens': body['usage']['prompt_tokens'], 'completion_tokens': body['usage']['completion_tokens'],
               'total_tokens': body['usage']['total_tokens'], 'cached_tokens': cached,
               'uncached_prompt_tokens': body['usage']['prompt_tokens'] - cached}
        check(row == screen.load(folder / 'result.json'), 'saved result')
        rows.append(row)
    summary, usage = screen.load(output / 'summary.json'), screen.load(output / 'usage.json')
    check(rows == summary['trials'], 'summary trials')
    check(pilot.aggregate(rows) == summary['arm_views'], 'shared arm totals')
    check(sum(r['total_tokens'] for r in rows) == summary['reported_total_tokens'] == usage['reported_total_tokens'], 'unique total usage')
    for ledger, key in [('reported_prompt_tokens', 'prompt_tokens'), ('reported_completion_tokens', 'completion_tokens'), ('reported_cached_tokens', 'cached_tokens')]:
        check(usage[ledger] == sum(r[key] for r in rows), 'usage ' + ledger)
    check(usage['accounting_complete'] and not usage['failed'], 'no hidden transport/schema errors')
    check(usage['attempted_requests'] == usage['responses'] == summary['actual_requests'] == len(rows), 'actual request count')
    check(sum(len(r['equivalent_arms']) for r in rows) == summary['logical_trials'] == protocol['logical_trials'], 'logical versus actual counts')
    return {'status': 'pass', 'checks': checks, 'model_calls': 0, 'actual_requests': len(rows),
            'reported_total_tokens': usage['reported_total_tokens'], 'arm_views': pilot.aggregate(rows)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['screen', 'pilot'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--save')
    args = parser.parse_args()
    result = audit_screen(args.output) if args.kind == 'screen' else audit_pilot(args.output)
    if args.save:
        screen.save(args.save, result)
    print(canonical(result).decode())
