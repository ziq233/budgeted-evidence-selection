"""Independent ledger replay for the named-tool provider-finish contract.

No model calls. New audit.json and analysis.json are written exclusively. A
stopped experiment is audited as stopped, including billed incomplete trials.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def verify_hashes(output, protocol):
    require(sha(output/'prepared.json') == protocol['prepared_sha256'], 'Prepared inputs hash mismatch')
    require(sha(output/'screen-protocol.json') == protocol['screen_protocol_sha256'], 'Screen protocol hash mismatch')
    screen = read(output/'screen-protocol.json')
    require(sha(output/'fixtures.json') == screen['fixtures_sha256'], 'Fixture hash mismatch')
    counts = {}
    for label, manifest in [('live', protocol['source_hashes']), ('screen', screen['source_hashes'])]:
        for name, expected in manifest.items():
            path = (ROOT/name).resolve()
            require(path.is_relative_to(ROOT), 'Manifest path outside project')
            require(sha(path) == expected, 'Frozen source hash mismatch: '+name)
        counts[label] = len(manifest)
    official_root = ROOT/'reproductions/concord-migration-contract-20261013/upstream'
    manifest_path = official_root.parent/'source-manifest.json'
    require(sha(manifest_path) == protocol['official']['manifest_sha256'], 'Official manifest changed')
    manifest = read(manifest_path)
    for name, item in manifest['files'].items():
        require(sha(official_root/name) == item['sha256'], 'Official listed source changed: '+name)
    extras = sorted(str(p.relative_to(official_root)) for p in official_root.rglob('*')
                    if p.is_file() and str(p.relative_to(official_root)) not in manifest['files'])
    require(extras == protocol['official']['existing_cache_extras'], 'Official tree extras changed')
    counts['official'] = len(manifest['files'])
    return counts


def group_summary(rows):
    out = {}
    for mode in sorted({r['mode'] for r in rows}):
        rr = [r for r in rows if r['mode'] == mode]
        out[mode] = {'n': len(rr), 'correct': sum(r['correct'] for r in rr),
            'incomplete': sum(r['incomplete'] for r in rr),
            'requests': sum(r['requests'] for r in rr),
            'total_tokens': sum(r['total_tokens'] for r in rr),
            'source_reads': sum(r['source_reads'] for r in rr)}
    return out


def paired(rows):
    by_key = {(r['case'], r['repeat'], r['mode']): r for r in rows}
    report = {}
    for control in ('stock', 'flat', 'flat_complete'):
        pairs = [(r, by_key[(r['case'], r['repeat'], control)]) for r in rows
                 if r['mode'] == 'tree' and (r['case'], r['repeat'], control) in by_key]
        tree_tokens = sum(a['total_tokens'] for a, _ in pairs)
        base_tokens = sum(b['total_tokens'] for _, b in pairs)
        report[control] = {'paired_trials': len(pairs),
            'distinct_factor_cases': len({a['case'] for a, _ in pairs}),
            'tree_total_tokens': tree_tokens, 'control_total_tokens': base_tokens,
            'tree_token_saving_fraction': (base_tokens-tree_tokens)/base_tokens if base_tokens else None,
            'tree_correct_control_wrong': sum(a['correct'] and not b['correct'] for a, b in pairs),
            'control_correct_tree_wrong': sum(b['correct'] and not a['correct'] for a, b in pairs),
            'tree_lower_tokens_pairs': sum(a['total_tokens'] < b['total_tokens'] for a, b in pairs),
            'tree_more_tokens_pairs': sum(a['total_tokens'] > b['total_tokens'] for a, b in pairs),
            'tree_incomplete': sum(a['incomplete'] for a, _ in pairs),
            'control_incomplete': sum(b['incomplete'] for _, b in pairs)}
    return report


def analyze(rows, cases, planned):
    factors = defaultdict(list)
    repeats = defaultdict(list)
    cells = defaultdict(list)
    for row in rows:
        repeats[row['repeat']].append(row)
        cell = cases[row['case']]['factors']
        cells[json.dumps(cell, sort_keys=True)].append(row)
        for key, value in cell.items():
            factors[(key, str(value))].append(row)
    relevant = sorted({t['case'] for t in planned})
    equality = []
    for case_id in relevant:
        modes = cases[case_id]['modes']
        equality.append({'case': case_id,
            'tree_flat_same_initial_messages': modes['tree']['messages'] == modes['flat']['messages'],
            'tree_flat_complete_same_initial_messages': modes['tree']['messages'] == modes['flat_complete']['messages']})
    return {'scope': 'Synthetic development conditions; factor variants and repeats are not independent natural tasks.',
        'completed_trial_count': len(rows), 'planned_trial_count': len(planned),
        'all_planned_trials_have_metrics': len(rows) == len(planned),
        'generator_seed_count': len({re.match(r's\d+', k).group() for k in relevant}),
        'overall': {'arms': group_summary(rows), 'tree_pairs': paired(rows)},
        'per_repeat': {str(k): {'arms': group_summary(v), 'tree_pairs': paired(v)} for k, v in sorted(repeats.items())},
        'per_factor': [{'factor': k[0], 'value': k[1], 'arms': group_summary(v), 'tree_pairs': paired(v)}
                       for k, v in sorted(factors.items())],
        'per_cell': [{'factors': json.loads(k), 'arms': group_summary(v), 'tree_pairs': paired(v)}
                     for k, v in sorted(cells.items())],
        'initial_projection_equality': equality,
        'equal_tree_flat_initial_cases': sum(r['tree_flat_same_initial_messages'] for r in equality),
        'equal_tree_flat_complete_initial_cases': sum(r['tree_flat_complete_same_initial_messages'] for r in equality),
        'cost_note': 'All provider input/output count, including cached input and failed/capped requests. This is continuation cost; the constructed seed history was not generated by a model.',
        'tree_attribution_note': 'Equal initial inputs with different later model actions do not demonstrate a tree selection effect.'}


def consistency(rows, cases, planned):
    """Descriptive paired replication; not a significance/generalization test."""
    keyed = {(r['case'], r['repeat'], r['mode']): r for r in rows}
    planned_cases = sorted({r['case'] for r in planned})
    conditions = []
    for case_id in planned_cases:
        contrasts = {}
        for control in ('stock', 'flat', 'flat_complete'):
            pairs = []
            for repeat in (1, 2):
                tree = keyed.get((case_id, repeat, 'tree'))
                baseline = keyed.get((case_id, repeat, control))
                if tree is None or baseline is None:
                    continue
                pairs.append({'repeat': repeat,
                    'tree_correct': tree['correct'], 'control_correct': baseline['correct'],
                    'tree_incomplete': tree['incomplete'], 'control_incomplete': baseline['incomplete'],
                    'tree_tokens': tree['total_tokens'], 'control_tokens': baseline['total_tokens'],
                    'saving_fraction': (baseline['total_tokens']-tree['total_tokens'])/baseline['total_tokens'],
                    'tree_reads': tree['source_reads'], 'control_reads': baseline['source_reads']})
            complete = len(pairs) == 2
            both_correct = complete and all(p['tree_correct'] and p['control_correct'] for p in pairs)
            savings_positive = complete and all(p['saving_fraction'] > 0 for p in pairs)
            initial_equal = cases[case_id]['modes']['tree']['messages'] == cases[case_id]['modes'][control]['messages']
            contrasts[control] = {'pairs': pairs, 'both_repeats_complete': complete,
                'both_arms_correct_in_both_repeats': both_correct,
                'positive_saving_in_both_repeats': savings_positive,
                'both_correct_and_lower_tokens_twice': both_correct and savings_positive,
                'same_initial_model_input': initial_equal,
                'mechanism_can_explain_difference': not initial_equal}
        conditions.append({'case': case_id, 'factors': cases[case_id]['factors'], 'contrasts': contrasts,
            'beats_stock_and_strong_control_twice_with_correct_answers': all(
                contrasts[k]['both_correct_and_lower_tokens_twice'] for k in ('stock','flat_complete'))})
    return {'definition': 'Positive paired token saving and both arms strictly correct in both scheduled repetitions. This is descriptive within-batch consistency, not statistical stability.',
        'unique_seed_count': 1,
        'cases': conditions,
        'conditions_beating_stock_twice': [r['case'] for r in conditions if r['contrasts']['stock']['both_correct_and_lower_tokens_twice']],
        'conditions_beating_strong_control_twice': [r['case'] for r in conditions if r['contrasts']['flat_complete']['both_correct_and_lower_tokens_twice']],
        'conditions_beating_both_twice': [r['case'] for r in conditions if r['beats_stock_and_strong_control_twice_with_correct_answers']],
        'limitations': ['Only seed zero receives live model evaluation.',
                       'Two repeats are insufficient to establish generalization to other wording, factual values, or models.',
                       'Tiny positive differences can reflect formatting or model variation; effect sizes and initial-input equality remain visible.']}


def run(output):
    output = Path(output)
    require(not (output/'audit.json').exists() and not (output/'analysis.json').exists(), 'Audit outputs already exist')
    protocol = read(output/'protocol.json')
    named_choice = {'type': 'function', 'function': {'name': 'next_action'}}
    require(protocol.get('tool_choice') == named_choice, 'Named-tool protocol is missing')
    parent = ROOT/'runs/concord-tree-synthetic-20261105-v1'
    for name in ('prepared.json', 'fixtures.json', 'screen-protocol.json'):
        require(sha(output/name) == sha(parent/name), 'Synthetic inputs changed from v1: '+name)
    counts = verify_hashes(output, protocol)
    # Imported only after verifying the frozen producer and its dependencies.
    from .live import CONTRACT, TOOLS, MAX_CALLS
    from experiments.concord_migration.transport import canonical, strict_usage, _strict_json
    from .transport import parse_named_message as _parse_message
    cases = {c['id']: c for c in read(output/'prepared.json')}
    planned = protocol['trials']
    failure = read(output/'failure.json') if (output/'failure.json').exists() else None
    summary = read(output/'summary.json') if (output/'summary.json').exists() else None
    require((failure is not None) != (summary is not None), 'Need exactly one terminal summary or failure record')
    usage = read(output/'usage.json')
    require((failure is not None) == bool(usage['failed']), 'Terminal failure status disagrees with ledger')
    totals = {'requests': 0, 'responses': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
              'total_tokens': 0, 'cached_tokens': 0}
    complete_rows, partial_rows, error_records = [], [], []
    expected_request_number = 1
    for trial in planned:
        folder = output/'trials'/trial['id']
        if not folder.exists():
            continue
        case = cases[trial['case']]
        prepared = case['modes'][trial['mode']]
        requests, responses = lines(folder/'requests.jsonl'), lines(folder/'responses.jsonl')
        errors = lines(folder/'api_errors.jsonl')
        totals['requests'] += len(requests)
        totals['responses'] += len(responses)
        require(len(responses) <= len(requests), 'More responses than requests')
        require(len(requests) <= MAX_CALLS, 'Trial exceeded continuation request cap')
        messages = copy.deepcopy(prepared['messages']); messages[0]['content'] += CONTRACT
        answer, reads, protocol_problem = None, [], None
        trial_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, 'cached_tokens': 0}
        for index, request in enumerate(requests):
            require(answer is None and protocol_problem is None, 'Trial continued after terminal answer or protocol failure')
            require(request['request_number'] == expected_request_number, 'Global request sequence mismatch')
            expected_request_number += 1
            require(request['trial_request_number'] == index+1, 'Trial request sequence mismatch')
            payload = {'model': protocol['model'], 'messages': messages, 'tools': TOOLS,
                'temperature': 0, 'enable_thinking': False, 'parallel_tool_calls': False,
                'stream': False, 'max_tokens': protocol['max_response_tokens'], 'tool_choice': named_choice}
            require(request['payload'] == payload, 'Request payload differs from reconstructed continuation')
            encoded = canonical(payload)
            require(request['payload_sha256'] == hashlib.sha256(encoded).hexdigest(), 'Request payload hash mismatch')
            require(request['serialized_bytes'] == len(encoded), 'Request byte count mismatch')
            if index >= len(responses):
                require(failure is not None and index == len(requests)-1, 'Unanswered request without terminal failure')
                continue
            response = responses[index]
            require(response['request_number'] == request['request_number'] and response['trial_request_number'] == index+1,
                    'Response sequence mismatch')
            raw = response['raw_response'].encode()
            require(hashlib.sha256(raw).hexdigest() == response['raw_response_sha256'], 'Response raw hash mismatch')
            require(len(raw) == response['raw_response_bytes'], 'Response raw byte count mismatch')
            try:
                body = _strict_json(response['raw_response'])
                require(body == response.get('response'), 'Parsed response differs from saved response')
                cached = strict_usage(body.get('usage'))
            except (ValueError, TypeError, AttributeError) as exc:
                protocol_problem = type(exc).__name__
                require(failure is not None and index == len(requests)-1, 'Invalid response without terminal failure')
                continue
            for key, source_key in [('prompt_tokens', 'prompt_tokens'), ('completion_tokens', 'completion_tokens'),
                                    ('total_tokens', 'total_tokens')]:
                trial_usage[key] += body['usage'][source_key]
                totals[key] += body['usage'][source_key]
            trial_usage['cached_tokens'] += cached; totals['cached_tokens'] += cached
            try:
                calls, content, finish = _parse_message(body, TOOLS)
                if len(calls) != 1:
                    raise ValueError('Expected exactly one call')
                call = calls[0]
                if call['name'] != 'next_action' or set(call['arguments']) != {'action', 'path', 'value'}:
                    raise ValueError('Expected exactly the next_action wrapper fields')
                messages.append({'role': 'assistant', 'content': content or None,
                    'tool_calls': [{'id': call['id'], 'type': 'function', 'function': {
                        'name': call['name'], 'arguments': canonical(call['arguments']).decode()}}]})
                if call['arguments']['action'] == 'answer':
                    if call['arguments']['path'] is not None or not isinstance(call['arguments']['value'], str):
                        raise ValueError('Invalid answer arguments')
                    answer = call['arguments']['value']
                    messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                     'name': 'next_action', 'content': 'Answer submitted.'})
                else:
                    if call['arguments']['action'] != 'read_source' or call['arguments']['value'] is not None:
                        raise ValueError('Invalid read arguments')
                    path = call['arguments']['path']
                    if not isinstance(path, str) or path not in prepared['sources']:
                        raise ValueError('Unknown source')
                    reads.append(path)
                    messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                     'name': 'next_action', 'content': prepared['sources'][path]})
            except (ValueError, TypeError, KeyError) as exc:
                protocol_problem = type(exc).__name__
                require(failure is not None and index == len(requests)-1, 'Protocol failure without terminal stop')
        repeat = re.fullmatch(re.escape(trial['case'])+r'--r([1-9]\d*)--'+re.escape(trial['mode']), trial['id'])
        require(repeat is not None, 'Unrecognized frozen repeat identifier')
        metrics_path = folder/'metrics.json'
        if metrics_path.exists():
            require(protocol_problem is None and len(responses) == len(requests), 'Metrics exist for invalid response trial')
            require(answer is not None or len(requests) == MAX_CALLS, 'Incomplete trial ended before cap')
            expected = {**trial, 'answer': answer, 'expected_answer': case['expected_answer'],
                'correct': answer is not None and answer.strip() == case['expected_answer'].strip(),
                'incomplete': answer is None, 'read_sources': reads, 'source_reads': len(reads),
                'requests': len(responses), **trial_usage,
                'uncached_prompt_tokens': trial_usage['prompt_tokens']-trial_usage['cached_tokens']}
            require(read(metrics_path) == expected, 'Trial metrics do not reconcile')
            require(read(folder/'final-messages.json') == messages, 'Final message continuation mismatch')
            complete_rows.append({**expected, 'repeat': int(repeat.group(1))})
        else:
            require(failure is not None and failure['trial'] == trial, 'Missing metrics outside failed trial')
            partial_rows.append({**trial, 'requests': len(requests), 'responses': len(responses),
                                 **trial_usage, 'protocol_problem': protocol_problem})
        error_records.append({'trial': trial['id'], 'transport_error_records': len(errors)})
    fields = {'attempted_requests': 'requests', 'responses': 'responses',
              'reported_prompt_tokens': 'prompt_tokens', 'reported_completion_tokens': 'completion_tokens',
              'reported_total_tokens': 'total_tokens', 'reported_cached_tokens': 'cached_tokens'}
    for key, total_key in fields.items():
        require(usage[key] == totals[total_key], 'Global usage mismatch: '+key)
    require(usage['reported_uncached_prompt_tokens'] == totals['prompt_tokens']-totals['cached_tokens'],
            'Global uncached input mismatch')
    require(totals['prompt_tokens']+totals['completion_tokens'] == totals['total_tokens'], 'Global token arithmetic mismatch')
    require(totals['requests'] <= protocol['max_requests'], 'Global request cap exceeded')
    require(totals['total_tokens'] <= protocol['budget_guard'], 'Global token guard exceeded')
    if summary is not None:
        require(len(complete_rows) == len(planned) and not partial_rows, 'Completed summary has missing trials')
        canonical_rows = [{k:v for k,v in r.items() if k != 'repeat'} for r in complete_rows]
        require(summary['trials'] == canonical_rows, 'Summary trial rows mismatch')
        for mode, arm in summary['arms'].items():
            rr = [r for r in complete_rows if r['mode'] == mode]
            for key, value in arm.items():
                require(sum(r[key] for r in rr) == value, 'Summary arm mismatch: '+mode+'/'+key)
        require(summary['usage'] == usage, 'Summary usage differs from ledger')
    else:
        canonical_rows = [{k:v for k,v in r.items() if k != 'repeat'} for r in complete_rows]
        require(failure['completed'] == canonical_rows, 'Failure completed rows mismatch')
    analysis = analyze(complete_rows, cases, planned)
    analysis['paid_partial_trials'] = partial_rows
    analysis['within_batch_consistency'] = consistency(complete_rows, cases, planned)
    audit = {'status': 'passed_completed_run' if summary is not None else 'passed_stopped_run',
        'experiment_completed': summary is not None, 'planned_trials': len(planned),
        'trials_with_metrics': len(complete_rows), 'partial_trials': partial_rows,
        'frozen_hashes_verified': counts, 'ledger_totals': totals,
        'transport_errors': sum(r['transport_error_records'] for r in error_records),
        'provider_accounting_complete': usage['accounting_complete'],
        'checks': ['Frozen source and fixture hashes', 'Exact initial and continued model inputs',
                   'Named next_action tool_choice in every exact request; one structured call per response',
                   'Raw provider finish_reason retained; only stop/tool_calls accepted for complete named calls',
                   'Tool contract and complete current source responses', 'Request and response hashes',
                   'Strict answer scoring', 'All provider usage and incomplete trial costs'],
        'model_calls_by_audit': 0,
        'limitations': ['Controlled synthetic continuation, not the native complete Concord agent loop.',
                       'Original seeded reading history has no measured model generation cost.',
                       'Factor variants and repeated runs do not establish independent task generalization.',
                       'Total tokens do not directly imply monetary cost or latency improvements.']}
    verify_hashes(output, protocol)
    save(output/'analysis.json', analysis)
    save(output/'audit.json', audit)
    print(json.dumps({'status':audit['status'], 'trials_with_metrics':len(complete_rows),
                      'reported_total_tokens':totals['total_tokens'], 'analysis':analysis['overall']}, ensure_ascii=False))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
