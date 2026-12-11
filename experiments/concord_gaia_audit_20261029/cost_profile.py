"""Offline role and repeated-input accounting for completed native task ledgers.

Only requests.jsonl, responses.jsonl and usage.json contents are inspected.
result.json existence is a completion marker; task answers/events are not read.
Provider tokens are authoritative. Component byte measurements are not tokens.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from experiments.concord_gaia_audit_20261029.trace_audit import audit_ledger, canonical, jsonl, strict_json


SUMMARY_LABELS = {'summary', 'summarize', 'summarise', 'summarization', 'summarisation',
                  'compress', 'compression', 'compaction', 'compact'}


def fraction(value, denominator):
    return value / denominator if denominator else None


def label_signals(request):
    """Explicit purpose labels only, never keyword-search task/system prose."""
    candidates = [('role', request['role'])]
    context = request.get('context', {})
    for key in ('phase', 'purpose', 'operation', 'request_kind', 'trace_tags'):
        value = context.get(key)
        if isinstance(value, str):
            candidates.append(('context.' + key, value))
        elif isinstance(value, list):
            candidates.extend(('context.' + key, item) for item in value if isinstance(item, str))
    return [{'field': key, 'label': value} for key, value in candidates
            if set(re.split(r'[^a-z]+', value.lower())) & SUMMARY_LABELS]


def describe_requests(rows):
    hashes = Counter()
    first_hash = None
    same_as_initial = 0
    primary_system_bytes = all_messages_bytes = payload_bytes = 0
    initial_system_repeated_bytes = 0
    text_system_bytes = text_all_bytes = 0
    wholly_text = True
    message_counts = []
    non_system_counts = []
    missing_system = []
    labeled = []
    per_request = []
    for row in rows:
        messages = row['payload']['messages']
        if not isinstance(messages, list):
            raise ValueError('Request messages must be a list')
        message_counts.append(len(messages))
        non_system_counts.append(sum(message['role'] != 'system' for message in messages))
        systems = [message for message in messages if message['role'] == 'system']
        first_system = systems[0] if systems else None
        digest = hashlib.sha256(canonical(first_system)).hexdigest() if first_system else None
        system_size = len(canonical(first_system)) if first_system else 0
        messages_size = len(canonical(messages))
        payload_size = len(canonical(row['payload']))
        if payload_size != row['serialized_bytes']:
            raise ValueError('Recorded request payload byte count differs from actual payload')
        if first_system is None:
            missing_system.append(row['request_number'])
        else:
            hashes[digest] += 1
            if first_hash is None:
                first_hash = digest
            elif digest == first_hash:
                same_as_initial += 1
                initial_system_repeated_bytes += system_size
        primary_system_bytes += system_size
        all_messages_bytes += messages_size
        payload_bytes += payload_size
        text_only = all(isinstance(message.get('content'), str) for message in messages)
        wholly_text = wholly_text and text_only
        if text_only:
            text_system_bytes += len(first_system['content'].encode('utf-8')) if first_system else 0
            text_all_bytes += sum(len(message['content'].encode('utf-8')) for message in messages)
        signals = label_signals(row)
        if signals:
            labeled.append({'request_number': row['request_number'], 'role': row['role'], 'signals': signals})
        per_request.append({'request_number': row['request_number'],
            'message_count': len(messages), 'first_system_message_sha256': digest,
            'first_system_message_json_utf8_bytes': system_size,
            'messages_json_utf8_bytes': messages_size, 'payload_json_utf8_bytes': payload_size})
    return {'requests': len(rows), 'maximum_message_count': max(message_counts, default=0),
        'maximum_non_system_message_count': max(non_system_counts, default=0),
        'minimum_message_count': min(message_counts, default=0),
        'first_system_distinct_whole_message_hashes': len(hashes),
        'first_system_whole_message_identical_across_all_requests': bool(rows) and not missing_system and len(hashes) == 1,
        'subsequent_requests_repeating_entire_initial_system_message': same_as_initial,
        'repeated_initial_system_message_json_utf8_bytes': initial_system_repeated_bytes,
        'first_system_hash_counts': dict(hashes), 'requests_without_system_message': missing_system,
        'first_system_message_json_utf8_bytes': primary_system_bytes,
        'messages_json_utf8_bytes': all_messages_bytes, 'payload_json_utf8_bytes': payload_bytes,
        'first_system_json_byte_fraction_of_messages_json': fraction(primary_system_bytes, all_messages_bytes),
        'all_request_message_contents_are_plain_text': wholly_text,
        'first_system_text_utf8_bytes': text_system_bytes if wholly_text else None,
        'all_message_text_utf8_bytes': text_all_bytes if wholly_text else None,
        'first_system_text_utf8_byte_fraction': fraction(text_system_bytes, text_all_bytes) if wholly_text else None,
        'summary_or_compression_metadata_label_signals': labeled, 'per_request': per_request}


def profile_task(directory):
    audit = audit_ledger(directory)
    rows = jsonl(directory / 'requests.jsonl', expected_empty=audit['attempts'] == 0)
    responses = jsonl(directory / 'responses.jsonl', expected_empty=audit['responses'] == 0)
    role_names = sorted({row['role'] for row in rows} | set(audit['roles']))
    roles = {}
    response_tools = []
    for response in responses:
        if response['redacted']:
            continue
        body = strict_json(response['raw_response'])
        for choice in body.get('choices', []):
            for call in choice.get('message', {}).get('tool_calls', []):
                name = call.get('function', {}).get('name')
                if isinstance(name, str):
                    response_tools.append({'request_number': response['request_number'],
                        'role': response['role'], 'function_name': name})
    for role in role_names:
        role_requests = [row for row in rows if row['role'] == role]
        actual = audit['roles'].get(role)
        usage = None if actual is None else {
            'accounted_responses': actual['requests'], 'prompt_tokens': actual['prompt_tokens'],
            'cached_prompt_tokens': actual['cached_tokens'],
            'non_cached_prompt_tokens': actual['prompt_tokens'] - actual['cached_tokens'],
            'completion_tokens': actual['completion_tokens'], 'total_tokens': actual['total_tokens']}
        roles[role] = {'provider_usage': usage, 'request_shape': describe_requests(role_requests)}
    return {'task_directory': directory.name, 'result_marker_present': True,
        'roles': roles, 'accounting_complete': audit['accounting_complete'],
        'integrity_issues': audit['integrity_issues'], 'unknown_usage': audit['unknown_usage'],
        'missing_response_request_numbers': audit['missing_response_request_numbers'],
        'latched_failure': audit['latched_failure'],
        'typed_response_tool_calls': response_tools,
        'input_sha256': {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ('requests.jsonl', 'responses.jsonl', 'usage.json') if (directory / name).exists()}}


def build_profile(run_directory, expected_tasks=12):
    directories = sorted(p for p in run_directory.iterdir() if p.is_dir() and re.match(r'^\d{2}-', p.name))
    completed = [p for p in directories if (p / 'result.json').exists()]
    indices = {int(p.name.split('-', 1)[0]) for p in completed}
    if len(indices) != len(completed) or not indices <= set(range(expected_tasks)):
        raise ValueError('Unexpected or duplicate task rank in run directory')
    tasks = [profile_task(p) for p in completed]
    totals = {}
    for role in sorted({role for task in tasks for role in task['roles']}):
        entries = [task['roles'][role] for task in tasks if role in task['roles']]
        accounted = [entry['provider_usage'] for entry in entries if entry['provider_usage'] is not None]
        fields = ('accounted_responses', 'prompt_tokens', 'cached_prompt_tokens', 'non_cached_prompt_tokens', 'completion_tokens', 'total_tokens')
        usage = {field: sum(entry[field] for entry in accounted) for field in fields}
        shapes = [entry['request_shape'] for entry in entries]
        sys_bytes = sum(x['first_system_message_json_utf8_bytes'] for x in shapes)
        message_bytes = sum(x['messages_json_utf8_bytes'] for x in shapes)
        text_only = all(x['all_request_message_contents_are_plain_text'] for x in shapes)
        sys_text = sum(x['first_system_text_utf8_bytes'] or 0 for x in shapes)
        all_text = sum(x['all_message_text_utf8_bytes'] or 0 for x in shapes)
        system_hashes = Counter()
        for shape in shapes:
            system_hashes.update(shape['first_system_hash_counts'])
        totals[role] = {**usage, 'requests': sum(x['requests'] for x in shapes),
            'maximum_message_count': max((x['maximum_message_count'] for x in shapes), default=0),
            'maximum_non_system_message_count': max((x['maximum_non_system_message_count'] for x in shapes), default=0),
            'first_system_distinct_whole_message_hashes_across_tasks': len(system_hashes),
            'first_system_whole_message_identical_across_all_role_requests': bool(shapes) and len(system_hashes) == 1 and all(not x['requests_without_system_message'] for x in shapes),
            'tasks_with_identical_whole_first_system_across_requests': sum(x['first_system_whole_message_identical_across_all_requests'] for x in shapes),
            'tasks_with_multiple_role_requests': sum(x['requests'] > 1 for x in shapes),
            'whole_initial_system_repeated_request_count': sum(x['subsequent_requests_repeating_entire_initial_system_message'] for x in shapes),
            'repeated_initial_system_message_json_utf8_bytes': sum(x['repeated_initial_system_message_json_utf8_bytes'] for x in shapes),
            'first_system_message_json_utf8_bytes': sys_bytes, 'messages_json_utf8_bytes': message_bytes,
            'first_system_json_byte_fraction_of_messages_json': fraction(sys_bytes, message_bytes),
            'first_system_text_utf8_bytes': sys_text if text_only else None,
            'all_message_text_utf8_bytes': all_text if text_only else None,
            'first_system_text_utf8_byte_fraction': fraction(sys_text, all_text) if text_only else None,
            'prompt_fraction_of_role_total_tokens': fraction(usage['prompt_tokens'], usage['total_tokens']),
            'cached_fraction_of_prompt_tokens': fraction(usage['cached_prompt_tokens'], usage['prompt_tokens'])}
    grand_total = sum(row['total_tokens'] for row in totals.values())
    grand_non_cached_prompt = sum(row['non_cached_prompt_tokens'] for row in totals.values())
    grand_output = sum(row['completion_tokens'] for row in totals.values())
    for row in totals.values():
        row['fraction_of_accounted_workflow_total_tokens'] = fraction(row['total_tokens'], grand_total)
        row['fraction_of_workflow_non_cached_prompt_tokens'] = fraction(row['non_cached_prompt_tokens'], grand_non_cached_prompt)
        row['fraction_of_workflow_completion_tokens'] = fraction(row['completion_tokens'], grand_output)
    labels = [{'task_directory': task['task_directory'], **signal}
        for task in tasks for values in task['roles'].values()
        for signal in values['request_shape']['summary_or_compression_metadata_label_signals']]
    all_markers = indices == set(range(expected_tasks))
    accounting_complete = all(task['accounting_complete'] for task in tasks)
    status = 'complete' if all_markers and accounting_complete else ('incomplete_accounting' if all_markers else 'partial')
    return {'generated_at': datetime.now(timezone.utc).isoformat(), 'status': status,
        'expected_tasks': expected_tasks, 'completed_result_markers': len(tasks),
        'all_expected_result_markers_present': all_markers,
        'pending_task_ranks': sorted(set(range(expected_tasks)) - indices),
        'scope': 'Only completed task request/response/usage ledgers. In-flight task contents are excluded, never interpreted as zero cost.',
        'roles': totals, 'accounted_workflow_total_tokens': grand_total, 'tasks': tasks,
        'observed_cost_concentration': {
            'largest_role_by_total_tokens': max(totals, key=lambda r: totals[r]['total_tokens']) if totals else None,
            'largest_role_by_non_cached_prompt_tokens': max(totals, key=lambda r: totals[r]['non_cached_prompt_tokens']) if totals else None,
            'workflow_non_cached_prompt_tokens': grand_non_cached_prompt,
            'workflow_completion_tokens': grand_output,
            'assessment': 'Use provider input/output and role shares to locate measured costs. Repeated first-system bytes locate a repeatedly transmitted component, but its exact token size, non-cached share, safely removable portion and savings are not established. No measured standalone context-rebuilding budget is identifiable from these journals.'},
        'component_measurement': {'token_source': 'Exact provider response usage, independently reconciled against usage.json.',
            'json_bytes': 'UTF-8 length of canonical JSON serialization of each whole first system message, divided by canonical messages-list bytes. This is a byte ratio, NOT a token ratio.',
            'text_bytes': 'Where every message content is a string, sum first system content UTF-8 bytes / sum all message content UTF-8 bytes; excludes JSON wrappers. Null for non-text mixtures. This is NOT a token ratio.',
            'history_message_count': 'Length of messages[] actually dispatched, including system/current messages; not the number of historical tools or user turns.',
            'cached_component_attribution': 'Provider cache tokens are aggregate prompt values. They cannot be assigned exactly to the system message, tool definitions or history.',
            'tokenizer_used': None, 'component_token_estimates_made': False},
        'summary_compression_evidence': {'observed_request_roles': sorted(totals),
            'explicit_metadata_label_signals': labels,
            'typed_response_tool_call_count': sum(len(task['typed_response_tool_calls']) for task in tasks),
            'context_rebuild_or_summary_token_cost': None,
            'summary_work_within_agent_responses': 'unknown; agent/online_judge roles do not rule out internal or task-level summarization.',
            'interpretation': 'Labels/tool names are audit signals, not proof of context-compression purpose. Native text actions and prose are not semantically classified. No metadata signal does not prove zero summary work.'},
        'interpretation_limits': ['Role totals locate observed spend; they do not establish removable tokens or a successful optimization.',
            'Whole-system repetition measures retransmitted bytes. Cached inputs may already be cheaper; byte repetition is not equal to non-cached tokens or bill savings.',
            'Agent and original online judge costs are separated but both included. Reducing scoring calls could change the benchmark and is not claimed as an agent improvement.',
            'A long maximum message list in a completed task does not establish repeated context rebuilding or update-related failure.',
            'No conclusion about all twelve tasks is complete until twelve result markers and complete accounting are present.']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-directory', type=Path, required=True)
    parser.add_argument('--expected-tasks', type=int, default=12)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = build_profile(args.run_directory, args.expected_tasks)
    output = args.output or args.run_directory / 'cost-profile.json'
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(json.dumps({'status': result['status'], 'completed_tasks': result['completed_result_markers'],
        'expected_tasks': args.expected_tasks, 'workflow_tokens': result['accounted_workflow_total_tokens'],
        'roles': result['roles']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
