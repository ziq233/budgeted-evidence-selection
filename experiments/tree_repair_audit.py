"""Independently reconcile all recorded calls and replay consumed dependencies."""
import argparse
import hashlib
import json
from pathlib import Path

from agentip.config import load_config
from experiments.concord_migration.transport import canonical, strict_usage
from experiments.tree_repair.core import Context
from experiments.tree_repair.pilot import messages, final_messages, score, upstream_check


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(folder):
    config = load_config()
    protocol = json.loads((folder / 'protocol.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    ledger = json.loads((folder / 'usage.json').read_text())
    cases = {c['id']: c for c in json.loads((folder / 'fixtures.json').read_text())}
    assert sha((folder / 'fixtures.json').read_bytes()) == protocol['fixtures_sha256']
    for name, expected in protocol['code_sha256'].items():
        assert sha((folder / 'code_snapshot' / name).read_bytes()) == expected
    sums = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, 'cached_tokens': 0}
    request_ids, trial_calls, responses_by_trial = [], {}, {}
    returned_models = set()
    for trial in sorted((folder / 'trials').iterdir()):
        requests = [json.loads(x) for x in (trial / 'requests.jsonl').read_text().splitlines()]
        responses = [json.loads(x) for x in (trial / 'responses.jsonl').read_text().splitlines()]
        result = json.loads((trial / 'result.json').read_text())
        assert len(requests) == len(responses) == result['usage']['requests']
        subtotal = dict.fromkeys(sums, 0)
        for req, resp in zip(requests, responses):
            payload = canonical(req['payload'])
            assert sha(payload) == req['payload_sha256']
            assert config.api_key.encode() not in payload
            assert req['payload']['tools'] == []
            assert req['payload']['model'] == protocol['model']
            assert req['request_number'] == resp['request_number']
            assert json.loads(resp['raw_response']) == resp['response']
            request_ids.append(req['request_number'])
            body = resp['response']; returned_models.add(body.get('model'))
            cached = strict_usage(body['usage'])
            for key in sums:
                value = cached if key == 'cached_tokens' else body['usage'][key]
                sums[key] += value; subtotal[key] += value
        for key in sums: assert subtotal[key] == result['usage'][key]
        trial_calls[trial.name] = requests
        responses_by_trial[trial.name] = responses
    assert sorted(request_ids) == list(range(1, len(request_ids)+1))
    assert ledger['attempted_requests'] == ledger['responses'] == len(request_ids)
    assert not ledger['failed'] and ledger['accounting_complete']
    for key in sums: assert ledger['reported_'+key] == sums[key]
    replayed = 0
    for case in cases.values():
        seed_result = next(x for x in summary['seeds'] if x['case'] == case['id'])
        seed = Context(case['before'], case['specs'])
        def replay(events, trial_name):
            cursor = 0
            def generate(spec, inputs):
                nonlocal cursor
                event = events[cursor]
                prompt = messages(spec, inputs)
                assert event['message_sha256'] == sha(canonical(prompt))
                assert event['dependencies'] == {x['id']: x['version'] for x in inputs}
                assert prompt == trial_calls[trial_name][cursor]['payload']['messages']
                assert event['text'] == responses_by_trial[trial_name][cursor]['response']['choices'][0]['message']['content']
                cursor += 1
                return event['text']
            return generate
        seed.prepare(replay(seed_result['events'], case['id']+'-prepare'))
        assert seed.records == seed_result['records']
        assert seed.read_trace == seed_result['read_trace']
        for result in [r for r in summary['results'] if r['case'] == case['id']]:
            trial_name = case['id']+'-'+result['arm']
            state = seed.clone()
            update = state.update(case['after'], seed.versions, 'tree', result['arm'] != 'observations_only')
            assert update == result['update']
            repaired = state.repair(result['arm'], case['target'], replay(result['events'], trial_name))
            assert repaired == result['repaired_nodes']
            assert state.records == result['records']
            assert final_messages(case, state) == trial_calls[trial_name][-1]['payload']['messages']
            assert result['answer'] == responses_by_trial[trial_name][-1]['response']['choices'][0]['message']['content']
            assert score(result['answer'], case)['correct'] == result['correct']
            assert sorted(state.stale_by_versions() & state.closure(case['target'])) == result['stale_in_target']
            assert all(result['flat_tree_equivalence'][k] for k in ['same_affected_nodes', 'same_repair_inputs', 'same_final_messages'])
            for key in sums:
                assert result['usage'][key] == result['repair_usage'][key] + result['final_usage'][key]
            replayed += 1
    assert replayed == summary['resume_trials'] == 12
    for arm, rollup in summary['arms'].items():
        selected = [r for r in summary['results'] if r['arm'] == arm]
        for key in sums: assert rollup[key] == sum(r['usage'][key] for r in selected)
    preparation = sum(r['usage']['total_tokens'] for r in summary['seeds'])
    ratios = {arm: {'resume_tokens': row['total_tokens'],
                   'including_shared_preparation': row['total_tokens']+preparation}
              for arm, row in summary['arms'].items()}
    lazy = summary['arms']['dependency_lazy']['total_tokens']
    for arm in ['observations_only', 'rebuild_all', 'dependency_eager']:
        base = summary['arms'][arm]['total_tokens']
        ratios[arm]['lazy_resume_change_percent'] = 100*(lazy/base-1)
        ratios[arm]['lazy_lifecycle_change_percent'] = 100*((lazy+preparation)/(base+preparation)-1)
    return {'status': 'passed', 'requests_reconciled': len(request_ids), 'usage': sums,
            'returned_models': sorted(returned_models), 'preparation_tokens': preparation,
            'resume_replays': replayed, 'frozen_code_files': len(protocol['code_sha256']),
            'no_model_executable_tools': True, 'credential_absent_from_payloads': True,
            'upstream': upstream_check(), 'comparisons': ratios}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); result = run(args.run)
    with args.output.open('x') as handle: json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
