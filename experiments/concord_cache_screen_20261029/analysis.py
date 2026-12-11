"""Independent, offline full-lifecycle analysis of a completed frozen screen.

No model/config loading, task execution, retries, partial-result inference or
post-hoc exclusion from the primary analysis. Prefix bytes are not model tokens.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
MODES = ('stock_concord', 'strong_dual', 'append_updates')
ROLES = ('agent', 'user_simulator')
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens',
              'cached_tokens', 'uncached_prompt_tokens')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percent_saving(candidate, control):
    require(control > 0, 'Cannot divide by a zero control cost')
    return 100.0 * (1.0 - candidate / control)


def stats(values):
    if not values:
        return {'count': 0}
    return {'count': len(values), 'sum': sum(values), 'mean': statistics.mean(values),
            'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def event_usage(event):
    value = event['response']['usage']
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        require(type(value.get(key)) is int and value[key] >= 0, 'Invalid token usage')
    cached = value['prompt_tokens_details']['cached_tokens']
    require(type(cached) is int and 0 <= cached <= value['prompt_tokens'], 'Invalid cached input')
    require(value['total_tokens'] == value['prompt_tokens'] + value['completion_tokens'],
            'Usage total does not reconcile')
    return {**{key: value[key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
            'cached_tokens': cached, 'uncached_prompt_tokens': value['prompt_tokens'] - cached}


def aggregate(rows):
    output = {'trials': len(rows), 'by_role': {}}
    for role in ROLES:
        selected = [event for row in rows for event in row['_events'] if event['role'] == role]
        values = [event_usage(event) for event in selected]
        output['by_role'][role] = {key: sum(value[key] for value in values) for key in TOKEN_KEYS}
        output['by_role'][role].update(requests=len(selected),
            response_seconds=sum(event['seconds'] for event in selected))
    output.update({key: sum(value[key] for value in output['by_role'].values()) for key in TOKEN_KEYS})
    output['requests'] = sum(value['requests'] for value in output['by_role'].values())
    output['api_response_seconds'] = sum(value['response_seconds'] for value in output['by_role'].values())
    scores = [row['official_evaluation']['similarity'] for row in rows]
    output['official_similarity'] = stats(scores)
    output['full_score_count'] = sum(score == 1 for score in scores)
    output['ended_count'] = sum(row['conversation_ended'] for row in rows)
    output['tool_error_trials'] = sum(row['status'] == 'tool_error' for row in rows)
    output['tool_errors'] = sum(row['tool_errors'] for row in rows)
    output['wall_seconds_including_setup_and_evaluation'] = stats([
        row['seconds_including_setup_and_evaluation'] for row in rows])
    output['non_api_residual_seconds'] = output['wall_seconds_including_setup_and_evaluation'].get('sum', 0) - output['api_response_seconds']
    output['changed_observation_trials'] = sum(
        row['projection']['counters'].get('changed_observation_exposures', 0) > 0 for row in rows)
    output['appended_update_messages'] = sum(
        row['projection']['counters'].get('appended_update_messages', 0) for row in rows)
    output['appended_query_updates'] = sum(
        row['projection']['counters'].get('appended_query_updates', 0) for row in rows)
    output['append_update_trials'] = sum(
        row['projection']['counters'].get('appended_query_updates', 0) > 0 for row in rows)
    return output


def message_bytes(messages):
    # Deliberately excludes the array closing bracket, which is replaced by a
    # comma even for ordinary append-only history. This is a diagnostic stream.
    return b'\n'.join(canonical(message) for message in messages)


def common_prefix_length(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def prefix_transitions(row):
    result = []
    for role in ROLES:
        events = [event for event in row['_events'] if event['role'] == role]
        for index, (before, after) in enumerate(zip(events, events[1:]), start=2):
            old, new = before['request']['messages'], after['request']['messages']
            a, b = message_bytes(old), message_bytes(new)
            previous, current = event_usage(before), event_usage(after)
            result.append({'trial': row['id'], 'mode': row['mode'], 'role': role,
                'request_ordinal_within_role': index,
                'previous_messages_are_exact_prefix': new[:len(old)] == old,
                'common_canonical_message_stream_prefix_bytes': common_prefix_length(a, b),
                'previous_message_stream_bytes': len(a), 'current_message_stream_bytes': len(b),
                'previous_cached_input_tokens': previous['cached_tokens'],
                'current_cached_input_tokens': current['cached_tokens'],
                'cached_token_count_decreased': current['cached_tokens'] < previous['cached_tokens'],
                'previous_cache_fraction': previous['cached_tokens']/previous['prompt_tokens'] if previous['prompt_tokens'] else None,
                'current_cache_fraction': current['cached_tokens']/current['prompt_tokens'] if current['prompt_tokens'] else None})
    return result


def without_nonce(event, trial):
    payload = deepcopy(event['request'])
    key = 'agent_nonce' if event['role'] == 'agent' else 'simulator_nonce'
    label = 'session' if event['role'] == 'agent' else 'simulator session'
    header = f'[Opaque cache-screen {label}: {trial[key]}]\n'
    text = payload['messages'][0]['content']
    require(text.startswith(header), 'Frozen nonce missing from initial system position')
    payload['messages'][0]['content'] = text[len(header):]
    return payload


def compare_request_histories(candidate, baseline):
    output = {}
    for role in ROLES:
        a = [event for event in candidate['_events'] if event['role'] == role]
        b = [event for event in baseline['_events'] if event['role'] == role]
        shared = 0
        for left, right in zip(a, b):
            if without_nonce(left, candidate) != without_nonce(right, baseline):
                break
            shared += 1
        output[role] = {'identical_initial_request_count_ignoring_only_nonce': shared,
            'first_different_request_ordinal': shared+1 if shared < min(len(a), len(b)) else None,
            'candidate_requests': len(a), 'baseline_requests': len(b),
            'all_common_requests_equal_ignoring_only_nonce': shared == min(len(a), len(b))}
    return output


def analyze(directory):
    directory = directory.resolve()
    summary_path = directory/'summary.json'
    require(summary_path.is_file(), 'Run is not complete: summary.json does not exist; no partial analysis performed')
    summary = read(summary_path)
    require(summary.get('status') == 'completed', 'Run summary is not completed')
    destination = directory/'analysis.json'
    require(not destination.exists(), 'Existing analysis.json will not be overwritten')
    protocol, ledger, rows = (read(directory/name) for name in ('protocol.json', 'usage.json', 'results.json'))
    require(not ledger['failed'], 'Run ledger is failed')
    require(len(rows) == len(protocol['trials']), 'Incomplete frozen trial population')
    require(len({row['id'] for row in rows}) == len(rows), 'Duplicate trial IDs')
    expected = {trial['id']: trial for trial in protocol['trials']}
    require(set(expected) == {row['id'] for row in rows}, 'Trial IDs differ from protocol')
    files = [directory/name for name in ('summary.json', 'protocol.json', 'results.json', 'usage.json', 'selection.json', 'initial-contexts.json')]
    source_checks = {}
    for name, digest in protocol['source_hashes'].items():
        frozen_path = directory/'source'/name
        require(sha(frozen_path) == digest, 'Frozen source mismatch: '+name)
        require(sha(ROOT/name) == digest, 'Live source changed since freeze: '+name)
        source_checks[name] = digest
    numbers = []
    transitions, cold = [], []
    for row in rows:
        require(all(row[key] == value for key, value in expected[row['id']].items()), 'Trial metadata mismatch')
        require(row['status'] in ('completed', 'tool_error'), 'Unexpected trial infrastructure failure')
        folder = directory/'trials'/row['id']
        paths = [folder/name for name in ('result.json', 'events.jsonl', 'requests.jsonl')]
        require(read(paths[0]) == row, 'Per-trial result does not match aggregate result')
        events, requests = read_lines(paths[1]), read_lines(paths[2])
        require(len(events) == len(requests) == row['usage']['model_calls'], 'Incomplete per-trial request accounting')
        for event, request in zip(events, requests):
            require('error' not in event and 'response' in event, 'Incomplete/error API event')
            require(event['role'] in ROLES, 'Unexpected API role')
            require(all(event[key] == value for key, value in request.items()), 'Request/event mismatch')
            require(hashlib.sha256(canonical(event['request'])).hexdigest() == event['payload_sha256'], 'Request hash mismatch')
            require(hashlib.sha256(event['raw_response'].encode()).hexdigest() == event['response_raw_sha256'], 'Response hash mismatch')
            require(json.loads(event['raw_response']) == event['response'], 'Response parse mismatch')
            require(math.isfinite(event['seconds']) and event['seconds'] >= 0, 'Invalid API duration')
            event_usage(event)
            numbers.append(event['request_number'])
            without_nonce(event, row)
        row['_events'] = events
        computed = aggregate([row])
        for key in TOKEN_KEYS:
            require(computed[key] == row['usage'][key], 'Stored trial usage mismatch: '+key)
        for role in ROLES:
            actual, stored = computed['by_role'][role], row['usage']['by_role'][role]
            require(all(actual[key] == stored[key] for key in TOKEN_KEYS), 'Stored role usage mismatch')
            require(actual['requests'] == stored['calls'], 'Stored role request mismatch')
            selected = [event for event in events if event['role'] == role]
            if selected:
                first = selected[0]
                cold.append({'trial': row['id'], 'mode': row['mode'], 'role': role,
                    **event_usage(first), 'api_seconds': first['seconds']})
        require(computed['non_api_residual_seconds'] >= -1e-6, 'API durations exceed full trial wall time')
        require(len([event for event in events if event['role'] == 'agent']) == len(row['projection']['projections']),
                'Projection/request counts differ')
        transitions.extend(prefix_transitions(row))
        files.extend(paths)
    require(sorted(numbers) == list(range(1, len(numbers)+1)), 'Global request IDs are not complete and unique')
    actual = aggregate(rows)
    require(actual['requests'] == ledger['attempts'] == ledger['responses'] == summary['actual_requests'], 'Global request ledger mismatch')
    require(actual['total_tokens'] == ledger['used'] == summary['actual_tokens'], 'Global token ledger mismatch')
    require(actual['cached_tokens'] == ledger['cached_tokens'], 'Global cache ledger mismatch')
    arms = {mode: aggregate([row for row in rows if row['mode'] == mode]) for mode in MODES}
    repeats = {str(repeat): {mode: aggregate([row for row in rows if row['mode'] == mode and row['repeat'] == repeat])
               for mode in MODES} for repeat in range(1, protocol['repeats']+1)}
    pairs, triggered_keys, untriggered_keys = [], set(), set()
    for task in protocol['tasks']:
        for repeat in range(1, protocol['repeats']+1):
            group = {row['mode']: row for row in rows if row['task'] == task and row['repeat'] == repeat}
            require(set(group) == set(MODES), 'Incomplete task/repeat triplet')
            candidate = group['append_updates']
            triggered = any(row['projection']['counters'].get('changed_observation_exposures', 0) for row in group.values())
            (triggered_keys if triggered else untriggered_keys).add((task, repeat))
            pair = {'task': task, 'repeat': repeat, 'any_arm_changed_observation': triggered, 'arms': {}, 'comparisons': {}}
            for mode, row in group.items():
                pair['arms'][mode] = {'trial': row['id'], 'official_similarity': row['official_evaluation']['similarity'],
                    'ended': row['conversation_ended'], 'status': row['status'], 'tool_errors': row['tool_errors'],
                    'total_tokens': row['usage']['total_tokens'], 'uncached_prompt_tokens': row['usage']['uncached_prompt_tokens'],
                    'changed_observation_exposures': row['projection']['counters'].get('changed_observation_exposures', 0),
                    'appended_query_updates': row['projection']['counters'].get('appended_query_updates', 0)}
            for mode in MODES[:2]:
                baseline = group[mode]
                pair['comparisons'][mode] = {
                    'candidate_score_at_least_baseline': candidate['official_evaluation']['similarity'] + 1e-12 >= baseline['official_evaluation']['similarity'],
                    'candidate_no_more_tool_errors': candidate['tool_errors'] <= baseline['tool_errors'],
                    'total_token_saving_percent': percent_saving(candidate['usage']['total_tokens'], baseline['usage']['total_tokens']),
                    'uncached_input_saving_percent': percent_saving(candidate['usage']['uncached_prompt_tokens'], baseline['usage']['uncached_prompt_tokens']),
                    'request_history_comparison': compare_request_histories(candidate, baseline)}
            pairs.append(pair)
    repeat_costs = {}
    for repeat, groups in repeats.items():
        candidate = groups['append_updates']
        repeat_costs[repeat] = {'uncached_input_saving_percent_vs_strong': percent_saving(
            candidate['uncached_prompt_tokens'], groups['strong_dual']['uncached_prompt_tokens']),
            'uncached_input_at_least_10pct_lower_than_strong': candidate['uncached_prompt_tokens'] <= 0.9*groups['strong_dual']['uncached_prompt_tokens'],
            'total_cost_diagnostic': {mode: {'saving_percent': percent_saving(candidate['total_tokens'], groups[mode]['total_tokens']),
                'no_more_than_5pct_above': candidate['total_tokens'] <= 1.05*groups[mode]['total_tokens']} for mode in MODES[:2]}}
    gate_parts = {'paired_scores_not_lower': all(comparison['candidate_score_at_least_baseline'] for pair in pairs for comparison in pair['comparisons'].values()),
        'paired_tool_errors_not_higher': all(comparison['candidate_no_more_tool_errors'] for pair in pairs for comparison in pair['comparisons'].values()),
        'each_repeat_uncached_input_at_least_10pct_lower_than_strong': all(v['uncached_input_at_least_10pct_lower_than_strong'] for v in repeat_costs.values()),
        'whole_batch_total_tokens_no_more_than_5pct_above_either_control': all(
            arms['append_updates']['total_tokens'] <= 1.05*arms[mode]['total_tokens'] for mode in MODES[:2])}
    prefixes = {}
    for mode in MODES:
        prefixes[mode] = {}
        for role in ROLES:
            selected = [row for row in transitions if row['mode'] == mode and row['role'] == role]
            prefixes[mode][role] = {'transitions': len(selected),
                'exact_previous_message_prefix_preserved': sum(row['previous_messages_are_exact_prefix'] for row in selected),
                'prefix_changed': sum(not row['previous_messages_are_exact_prefix'] for row in selected),
                'cached_token_count_decreases': sum(row['cached_token_count_decreased'] for row in selected),
                'prefix_changed_and_cached_count_decreased': sum(not row['previous_messages_are_exact_prefix'] and row['cached_token_count_decreased'] for row in selected)}
    sensitivity = {'label': 'Post-hoc mechanism diagnostic only; all trials remain in primary analysis. Triplets retained together if any arm exposed changed observations; this can itself depend on stochastic paths.',
        'triggered_triplets': len(triggered_keys), 'untriggered_triplets': len(untriggered_keys),
        'arms_in_triggered_triplets': {mode: aggregate([row for row in rows if row['mode'] == mode and (row['task'], row['repeat']) in triggered_keys]) for mode in MODES},
        'untriggered_triplet_keys': [{'task': task, 'repeat': repeat} for task, repeat in sorted(untriggered_keys)]}
    hashes = {str(path.relative_to(directory)): sha(path) for path in files}
    output = {'schema': 'concord-cache-native-independent-analysis-v1', 'status': 'completed',
        'input_run': str(directory), 'source_hashes': source_checks,
        'analysis_source_sha256': sha(__file__), 'input_file_sha256': hashes,
        'actual_billed': actual, 'arms': arms, 'repeats': repeats, 'paired_results': pairs,
        'gate': {'frozen_text': protocol['gate'], 'components': gate_parts, 'passed': all(gate_parts.values()),
                 'repeat_costs': repeat_costs, 'interpretation': 'Score/error comparisons are pairwise. Noncached input is tested in each repeat; the total-token ceiling uses the full batch, with per-repeat ceilings additionally disclosed. This screen does not prove statistical noninferiority.'},
        'mechanism_sensitivity': sensitivity, 'prefix_summary': prefixes, 'prefix_transitions': transitions,
        'first_requests_by_trial_role': cold,
        'first_request_cache_by_role': {role: {'count': sum(row['role'] == role for row in cold),
            'positive_cached_count': sum(row['role'] == role and row['cached_tokens'] > 0 for row in cold),
            'cached_tokens': stats([row['cached_tokens'] for row in cold if row['role'] == role])} for role in ROLES},
        'limitations': ['Nonce-only removal is used solely for cross-arm diagnostic comparison; tool IDs and other text are never normalized.',
            'Canonical message-stream byte prefixes are not model token prefixes, cache block identities or provider serialization.',
            'Cached-token drops and prefix changes are observations, not causal attribution; no server cache eviction, routing, queue or TTFT data exists.',
            'Trial wall time includes initialization, local work, API responses and official evaluation. It does not measure model decoding token/s.',
            'Candidate combines persistent layout and query-level deduplication; their individual effects are not isolated.',
            'All official tool-error terminal outcomes and all nonintervened trials remain in primary totals. Calibration and earlier failed batches are separate additional spending.']}
    require(all(sha(directory/name) == digest for name, digest in hashes.items()), 'Inputs changed during analysis')
    with destination.open('xb') as handle:
        handle.write(canonical(output)+b'\n')
    print(json.dumps({'analysis': str(destination), 'gate': output['gate'],
        'arms': {mode: {key: values[key] for key in ('trials', 'total_tokens', 'uncached_prompt_tokens', 'requests', 'official_similarity', 'tool_errors', 'changed_observation_trials', 'appended_query_updates')} for mode, values in arms.items()}}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    analyze(parser.parse_args().output)
