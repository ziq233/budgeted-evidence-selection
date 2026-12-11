"""Read-only reconciliation of every batch, including stopped/protocol failures."""
import argparse
import hashlib
import json
from pathlib import Path

from agentip.config import load_config
from experiments.concord_migration.transport import canonical, strict_usage


def audit(run):
    config = load_config()
    protocol = json.loads((run / 'protocol.json').read_text())
    ledger = json.loads((run / 'usage.json').read_text())
    fields = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens')
    total = dict.fromkeys(fields, 0)
    attempts = responses = completed = correct = searches = 0
    trials = []
    request_numbers = []
    for path, expected in protocol['code_sha256'].items():
        assert hashlib.sha256((run / 'code_snapshot' / path).read_bytes()).hexdigest() == expected
    assert hashlib.sha256((run / 'fixtures.json').read_bytes()).hexdigest() == protocol['fixtures_sha256']
    for trial in sorted((run / 'trials').iterdir()):
        request_rows = [json.loads(x) for x in (trial / 'requests.jsonl').read_text().splitlines()]
        response_rows = [json.loads(x) for x in (trial / 'responses.jsonl').read_text().splitlines()]
        attempts += len(request_rows)
        responses += len(response_rows)
        assert len(request_rows) == len(response_rows), 'Missing response'
        subtotal = dict.fromkeys(fields, 0)
        for request, response in zip(request_rows, response_rows):
            payload = canonical(request['payload'])
            assert config.api_key.encode() not in payload
            assert hashlib.sha256(payload).hexdigest() == request['payload_sha256']
            assert request['serialized_bytes'] == len(payload)
            assert request['payload']['tools'] == protocol['tools']
            assert request['payload']['model'] == protocol['model']
            assert request['request_number'] == response['request_number']
            request_numbers.append(request['request_number'])
            assert json.loads(response['raw_response']) == response['response']
            actual_usage = response['response']['usage']
            cached = strict_usage(actual_usage)
            for key in fields:
                value = cached if key == 'cached_tokens' else actual_usage[key]
                subtotal[key] += value
                total[key] += value
        result_path = trial / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        if result:
            for key in fields:
                assert result['usage'][key] == subtotal[key]
            assert result['usage']['requests'] == len(request_rows)
            for search in result.get('search_audit', []):
                assert search['exact_equality']
                searches += 1
            if not trial.name.endswith('-intake'):
                completed += 1
                correct += int(result['correct'])
        trials.append({'trial': trial.name, 'requests': len(request_rows),
                       'intake': trial.name.endswith('-intake'),
                       'has_result': result is not None, 'correct': result.get('correct') if result else None,
                       'usage': subtotal})
    assert sorted(request_numbers) == list(range(1, attempts + 1))
    assert ledger['attempted_requests'] == attempts and ledger['responses'] == responses
    for key in fields:
        assert ledger['reported_' + key] == total[key]
    assert total['prompt_tokens'] - total['cached_tokens'] == ledger['reported_uncached_prompt_tokens']
    summary_path = run / 'summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        assert summary['trials'] == completed
        assert completed == len(protocol['order']) * len(protocol['arms'])
        for arm, rollup in summary['arms'].items():
            selected = [r for r in trials if r['trial'].endswith('-' + arm)]
            assert rollup['correct'] == sum(r['correct'] for r in selected)
            for key in fields:
                assert rollup[key] == sum(r['usage'][key] for r in selected)
    return {'run': str(run), 'batch_failed': ledger['failed'], 'failure': ledger['failure'],
            'billing_reconciled': True, 'requests': attempts, 'responses': responses,
            'completed_resume_trials': completed, 'correct_completed_resume_trials': correct,
            'protocol_failed_resume_trials': sum(not r['intake'] and not r['has_result'] for r in trials),
            'protocol_failed_intakes': sum(r['intake'] and not r['has_result'] for r in trials),
            'flat_tree_equal_live_queries': searches, 'credential_absent_from_payloads': True,
            'frozen_code_files_verified': len(protocol['code_sha256']), 'usage': total, 'trials': trials}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows = [audit(run) for run in args.runs]
    value = {'batches': rows,
             'combined_reported_tokens': sum(row['usage']['total_tokens'] for row in rows),
             'combined_requests': sum(row['requests'] for row in rows)}
    assert value['combined_reported_tokens'] <= 200000
    with args.output.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in value.items() if k != 'batches'}))
    for row in rows:
        print(json.dumps({k: v for k, v in row.items() if k != 'trials'}))
