"""Independent native cache-screen audit; never invokes a model or grader."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from agentip.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(run):
    if not (run/'summary.json').exists() and not (run/'failure.json').exists():
        raise RuntimeError('Run is not terminal; do not audit a moving live ledger')
    protocol, results, ledger = [read(run/name) for name in
        ('protocol.json', 'results.json', 'usage.json')]
    secret = load_config().api_key.encode()
    assert secret
    frozen_files = [p for p in run.rglob('*') if p.is_file() and p.name != 'independent-audit.json']
    manifest = {str(p.relative_to(run)): sha(p) for p in frozen_files}
    for path in frozen_files:
        assert secret not in path.read_bytes(), 'Configured credential in output; do not print content'
    for name, digest in protocol['source_hashes'].items():
        assert sha(run/'source'/name) == digest, 'Frozen source snapshot mismatch'
    assert sha(run/'initial-contexts.json') == protocol['initial_context_file_hash']
    initial = read(run/'initial-contexts.json')
    assert set(initial) == set(protocol['tasks'])
    for name in initial:
        assert hashlib.sha256(canonical(initial[name])).hexdigest() == protocol['initial_context_hashes'][name]
    namespace_values = [t[key] for t in protocol['trials'] for key in ('agent_nonce', 'simulator_nonce')]
    assert len(namespace_values) == len(set(namespace_values))
    expected = {t['id']: t for t in protocol['trials']}
    assert len(expected) == len(protocol['trials'])
    assert [r['id'] for r in results] == [r['id'] for r in protocol['trials'][:len(results)]]
    totals, by_role, numbers, trial_rows, first_agent_hashes = Counter(), {}, [], [], {}
    for record in results:
        trial = expected[record['id']]
        assert all(record[k] == trial[k] for k in trial)
        folder = run/'trials'/record['id']
        assert read(folder/'result.json') == record
        requests, events = lines(folder/'requests.jsonl'), lines(folder/'events.jsonl')
        assert len(requests) == len(events), 'Missing response event; cannot claim complete billing'
        own, previous_agent, prefix_checks = Counter(), None, 0
        for index, (req, event) in enumerate(zip(requests, events), 1):
            assert all(event[k] == value for k, value in req.items()), 'Network pre-write differs from final event'
            assert event['trial_request_number'] == index
            numbers.append(event['request_number'])
            payload = event['request']
            assert hashlib.sha256(canonical(payload)).hexdigest() == event['payload_sha256']
            raw = event['raw_response'].encode()
            assert hashlib.sha256(raw).hexdigest() == event['response_raw_sha256']
            assert json.loads(raw) == event['response']
            assert payload['model'] == protocol['model']
            assert payload['temperature'] == protocol['temperature'] == 0
            assert payload['enable_thinking'] is False and payload['stream'] is False
            assert payload['parallel_tool_calls'] is False
            assert payload['max_tokens'] == protocol['max_output_tokens']
            role = event['role']
            assert role in ('agent', 'user_simulator')
            system = payload['messages'][0]
            assert system['role'] == 'system'
            header = ('[Opaque cache-screen session: '+trial['agent_nonce']+']\n'
                if role == 'agent' else '[Opaque cache-screen simulator session: '+trial['simulator_nonce']+']\n')
            assert system['content'].startswith(header)
            if role == 'agent':
                assert system['content'].endswith(protocol['common_guidance'])
                if record['id'] not in first_agent_hashes:
                    normalized = json.loads(json.dumps(payload))
                    normalized['messages'][0]['content'] = system['content'][len(header):]
                    first_agent_hashes[record['id']] = hashlib.sha256(canonical(normalized)).hexdigest()
                if previous_agent is not None and trial['mode'] == 'append_updates':
                    assert payload['messages'][:len(previous_agent)] == previous_agent
                    prefix_checks += 1
                previous_agent = payload['messages']
            u = event['response']['usage']
            assert all(type(u[k]) is int and u[k] >= 0 for k in ('prompt_tokens','completion_tokens','total_tokens'))
            assert u['prompt_tokens'] + u['completion_tokens'] == u['total_tokens']
            cached = u['prompt_tokens_details']['cached_tokens']
            assert type(cached) is int and 0 <= cached <= u['prompt_tokens']
            assert math.isfinite(event['seconds']) and event['seconds'] >= 0
            values = {k:u[k] for k in ('prompt_tokens','completion_tokens','total_tokens')}
            values.update(cached_tokens=cached, uncached_prompt_tokens=u['prompt_tokens']-cached,
                          model_calls=1, response_seconds=event['seconds'])
            own.update(values)
            totals.update(values)
            by_role.setdefault(role, Counter()).update(values)
        if 'usage' in record:
            for key, value in own.items():
                if key == 'response_seconds':
                    assert math.isclose(value, record['usage'][key], rel_tol=1e-12, abs_tol=1e-12)
                else:
                    assert value == record['usage'][key], 'Trial usage mismatch'
        assert record['seconds_including_setup_and_evaluation'] >= own['response_seconds']
        groups = record['execution']['groups']
        failures = [i for i, group in enumerate(groups) if group['selected_group_failed']]
        if failures:
            assert failures == [len(groups)-1], 'Execution continued after a known tool failure'
            failed_calls = set(groups[-1]['selected_call_ids'])
            agent_events = [e for e in events if e['role']=='agent']
            last_calls = {c['id'] for c in agent_events[-1]['response']['choices'][0]['message'].get('tool_calls',[])}
            assert failed_calls <= last_calls, 'Model continued after failed tool'
        trial_rows.append({'id':trial['id'], 'task':trial['task'], 'mode':trial['mode'],
            'repeat':trial['repeat'], 'status':record['status'], 'usage':dict(own),
            'similarity':record.get('official_evaluation',{}).get('similarity'),
            'conversation_ended':record.get('conversation_ended'),
            'tool_failure_count':len(failures), 'append_prefix_checks':prefix_checks,
            'changed_observation_exposures':record['projection']['counters'].get('changed_observation_exposures',0),
            'appended_query_updates':record['projection']['counters'].get('appended_query_updates',0)})
    assert numbers == list(range(1,len(numbers)+1))
    assert ledger['attempts'] == ledger['responses'] == totals['model_calls']
    assert ledger['used'] == totals['total_tokens'] and ledger['cached_tokens'] == totals['cached_tokens']
    paired_initial = {}
    for task in protocol['tasks']:
        for repeat in (1,2):
            ids = [t['id'] for t in protocol['trials'] if t['task']==task and t['repeat']==repeat]
            observed = [first_agent_hashes[i] for i in ids if i in first_agent_hashes]
            if len(observed)==3:
                paired_initial[f'{task}--r{repeat}'] = len(set(observed))==1
                assert paired_initial[f'{task}--r{repeat}'], 'Initial agent input differs beyond session nonce'
    completed = len(results)==len(protocol['trials']) and (run/'summary.json').exists()
    gate = None
    repeat_totals = {}
    if completed:
        summary = read(run/'summary.json')
        assert summary['actual_tokens']==totals['total_tokens']
        assert summary['actual_requests']==totals['model_calls']
        for arm, aggregated in summary['arms'].items():
            selected = [t for t in trial_rows if t['mode']==arm]
            assert aggregated['trials']==len(selected)
            for key in ('total_tokens','prompt_tokens','completion_tokens','cached_tokens','uncached_prompt_tokens','model_calls'):
                assert aggregated[key]==sum(t['usage'][key] for t in selected)
        score_checks = []
        error_checks = []
        for task in protocol['tasks']:
            for repeat in (1,2):
                arms = {t['mode']:t for t in trial_rows if t['task']==task and t['repeat']==repeat}
                candidate = arms['append_updates']
                for name in ('stock_concord','strong_dual'):
                    score_checks.append(candidate['similarity'] >= arms[name]['similarity'])
                    error_checks.append(candidate['tool_failure_count'] <= arms[name]['tool_failure_count'])
        cost_checks = []
        for repeat in (1,2):
            arms = {arm:{key:sum(t['usage'][key] for t in trial_rows if t['repeat']==repeat and t['mode']==arm)
                          for key in ('total_tokens','uncached_prompt_tokens')}
                    for arm in ('stock_concord','strong_dual','append_updates')}
            repeat_totals[str(repeat)] = arms
            cost_checks.append(arms['append_updates']['uncached_prompt_tokens'] <= .9*arms['strong_dual']['uncached_prompt_tokens'])
            cost_checks.extend(arms['append_updates']['total_tokens'] <= 1.05*arms[baseline]['total_tokens']
                               for baseline in ('stock_concord','strong_dual'))
        gate={'all_paired_scores_not_lower':all(score_checks), 'paired_score_comparisons':len(score_checks),
              'all_paired_tool_errors_not_higher':all(error_checks),
              'uncached_and_total_cost_thresholds_each_repeat':all(cost_checks),
              'passes_exploratory_gate':all(score_checks+error_checks+cost_checks)}
    for path, digest in manifest.items():
        assert sha(run/path)==digest, 'Input changed during independent audit'
    audit={'status':'passed', 'run_complete':completed, 'recorded_trials':len(results),
        'planned_trials':len(protocol['trials']), 'known_complete_billing':True,
        'all_requests_matched_to_raw_response':True, 'totals':dict(totals),
        'by_role':{k:dict(v) for k,v in by_role.items()}, 'trials':trial_rows,
        'initial_inputs_equal_beyond_nonce':paired_initial, 'repeat_totals':repeat_totals,
        'gate':gate, 'source_snapshot_hashes_verified':len(protocol['source_hashes']),
        'initial_world_file_and_content_hashes_verified':True,
        'configured_api_key_absent_from_run_files':True,
        'input_sha256':manifest, 'auditor_sha256':sha(Path(__file__)),
        'new_audit_model_calls':0, 'new_audit_paid_tokens':0,
        'limitations':['Full task timer includes setup, common complete-query adapter, model calls, serialization and grading.',
            'Cached input counts and opaque namespaces do not guarantee isolated or constant server cache behavior.',
            'Original user simulator is another sampled model; paths can diverge before any intervention.',
            'Scores are official evaluator outputs; five task configurations and two repeats do not establish noninferiority.',
            'Runtime audit metadata excludes graders from projection interfaces; this audit does not prove arbitrary future code free of leakage.',
            'Incomplete batches have no efficacy gate conclusion. Their paid tokens remain experiment overhead.']}
    with (run/'independent-audit.json').open('xb') as handle:
        handle.write(canonical(audit)+b'\n')
    print(json.dumps({k:audit[k] for k in ('status','run_complete','recorded_trials','planned_trials','known_complete_billing','totals','gate')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True,type=Path)
    args=parser.parse_args()
    main(args.run.resolve())
