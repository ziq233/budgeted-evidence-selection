"""Measure simultaneously visible identical read-only bodies in frozen ACM logs.

This replays original archive boundaries, never compacts or changes a prompt,
never calls a model, and never interprets body bytes as tokens or end-to-end
savings. A historical re-read whose earlier body is archived is counted
separately from redundant evidence simultaneously present in live history.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from .acm_audit import reconstruct_trace, canonical, digest, FORBIDDEN_FIELDS

ROOT = Path(__file__).resolve().parents[2]
READ_ONLY = frozenset(('search', 'get_document'))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def analyze(data):
    rebuilt = reconstruct_trace(data)
    raw = data['raw_history']
    archives = {row['summary_id']: row for row in rebuilt['archives']}
    archive_at_output = {}
    for node in rebuilt['natural_llm_nodes']:
        if node['kind'] == 'manage_context':
            archive_at_output[node['raw_message_index']] = archives[node['operation_params']['summary_id']]
    calls, evidence, previous = {}, {}, defaultdict(list)
    live, decisions, repeats = [], [], []
    repeat_counts, ever_visible_extra_indices = Counter(), set()
    for index, message in enumerate(raw):
        if message['role'] == 'assistant':
            groups = defaultdict(list)
            for earlier in live:
                if earlier in evidence:
                    groups[evidence[earlier]['identity']].append(earlier)
            extra_bytes = 0
            extra_bodies = 0
            by_tool = Counter()
            duplicate_groups = []
            for indices in groups.values():
                if len(indices) < 2:
                    continue
                first = evidence[indices[0]]
                redundant = indices[1:]
                amount = len(redundant) * first['body_bytes']
                extra_bytes += amount
                extra_bodies += len(redundant)
                by_tool[first['tool']] += amount
                ever_visible_extra_indices.update(redundant)
                duplicate_groups.append({'tool': first['tool'], 'raw_output_indices': indices,
                    'redundant_body_count': len(redundant), 'redundant_body_bytes': amount})
            decisions.append({'assistant_raw_index': index,
                'live_raw_indices': list(live), 'live_message_count': len(live),
                'live_history_serialized_bytes': len(canonical([raw[i] for i in live]).encode()),
                'visible_readonly_body_bytes': sum(evidence[i]['body_bytes'] for i in live if i in evidence),
                'redundant_body_bytes': extra_bytes, 'redundant_body_count': extra_bodies,
                'redundant_body_bytes_by_tool': dict(by_tool), 'duplicate_groups': duplicate_groups})
        for call in message.get('tool_calls', []):
            require(call['id'] not in calls, 'Repeated tool call identifier')
            args = call['function']['arguments']
            args = json.loads(args) if isinstance(args, str) else args
            calls[call['id']] = {'tool': call['function']['name'], 'args_hash': digest(canonical(args))}
        if message['role'] == 'tool':
            call = calls[message['tool_call_id']]
            content = message['content']
            if call['tool'] in READ_ONLY and content and not content.startswith('Error:'):
                identity = (call['tool'], call['args_hash'], digest(content))
                if previous[identity]:
                    visible = [i for i in previous[identity] if i in live]
                    classification = 'earlier_full_body_visible' if visible else 'all_earlier_full_bodies_archived'
                    repeat_counts[(call['tool'], classification)] += 1
                    repeats.append({'tool': call['tool'], 'raw_output_index': index,
                        'prior_identical_output_indices': list(previous[identity]),
                        'prior_identical_outputs_still_visible': visible,
                        'classification': classification, 'body_bytes': len(content.encode())})
                evidence[index] = {'identity': identity, 'tool': call['tool'], 'body_bytes': len(content.encode())}
                previous[identity].append(index)
            if index in archive_at_output:
                source_indices = archive_at_output[index]['source_raw_indices']
                require(all(i in live for i in source_indices), 'Archive contains a non-live message')
                positions = [live.index(i) for i in source_indices]
                require(positions == list(range(min(positions), max(positions)+1)), 'Archive is not contiguous')
                removed = set(source_indices)
                live = [i for i in live if i not in removed]
        live.append(index)
    require([raw[i] for i in live] == data['history'], 'Final live history reconstruction differs')
    for row in repeats:
        row['observed_as_redundant_body_at_a_later_original_decision'] = row['raw_output_index'] in ever_visible_extra_indices
    totals = {name: sum(row[name] for row in decisions) for name in
        ('redundant_body_bytes', 'redundant_body_count', 'visible_readonly_body_bytes', 'live_history_serialized_bytes')}
    return {'original_assistant_decisions': len(decisions),
        'decisions_with_simultaneously_visible_duplicate_bodies': sum(row['redundant_body_count'] > 0 for row in decisions),
        'peak_redundant_body_bytes_at_one_decision': max((row['redundant_body_bytes'] for row in decisions), default=0),
        'cumulative_over_decisions': totals,
        'unique_output_bodies_observed_as_redundant': len(ever_visible_extra_indices),
        'repeat_counts': [{'tool': tool, 'classification': classification, 'count': count}
                          for (tool, classification), count in sorted(repeat_counts.items())],
        'repeated_read_events': repeats, 'decisions': decisions,
        'reconstructed_final_history_exact': True}


def run(directory, output):
    protocol_path = directory/'sample-protocol.json'
    listing_path = directory/'listing.json'
    downloads_path = directory/'downloads.jsonl'
    completion_path = directory/'download-summary.json'
    protocol = json.loads(protocol_path.read_text())
    listing = json.loads(listing_path.read_text())
    completion = json.loads(completion_path.read_text())
    require(digest(listing_path.read_bytes()) == protocol['listing_sha256'], 'Listing hash mismatch')
    candidates = [row for row in listing if row['type'] == 'file'
                  and re.fullmatch(r'memtool/run1/run_\d+\.json', row['path'])]
    selected = sorted(candidates, key=lambda row: digest(protocol['seed']+':'+row['path']))[:24]
    require(len(selected) == 24 and selected == protocol['selected'], 'Frozen selection mismatch')
    require(completion['status'] == 'completed' and completion['files'] == 24, 'Incomplete frozen download')
    records = [json.loads(line) for line in downloads_path.read_text().splitlines()]
    require(len(records) == 24, 'Download manifest count mismatch')
    sources = {str(path): digest(path.read_bytes()) for path in
        (Path(__file__), Path(__file__).with_name('acm_audit.py'), protocol_path, listing_path,
         downloads_path, completion_path)}
    traces = []
    for selected_item, record in zip(selected, records, strict=True):
        require(record['remote_path'] == selected_item['path'], 'Download order differs')
        path = directory/'raw'/Path(record['remote_path']).name
        body = path.read_bytes()
        require(digest(body) == record['sha256'] and len(body) == selected_item['size'], 'Raw trace hash/size differs')
        sources[str(path)] = record['sha256']
        data = json.loads(body)
        result = analyze(data)
        altered = {**data, **{key: {'poisoned_for_audit': True} for key in FORBIDDEN_FIELDS}}
        require(result == analyze(altered), 'Answer/rating fields influenced opportunity audit')
        traces.append({'remote_path': record['remote_path'], 'source_sha256': record['sha256'], **result})
    repeated = Counter()
    by_tool_bytes = Counter()
    for trace in traces:
        for row in trace['repeat_counts']:
            repeated[(row['tool'], row['classification'])] += row['count']
        for row in trace['decisions']:
            by_tool_bytes.update(row['redundant_body_bytes_by_tool'])
    totals = {key: sum(t['cumulative_over_decisions'][key] for t in traces)
              for key in traces[0]['cumulative_over_decisions']}
    summary = {'status': 'passed', 'frozen_traces': len(traces), 'zero_opportunity_traces_retained': sum(
        t['decisions_with_simultaneously_visible_duplicate_bodies'] == 0 for t in traces),
        'original_assistant_decisions': sum(t['original_assistant_decisions'] for t in traces),
        'decisions_with_simultaneously_visible_duplicate_bodies': sum(
            t['decisions_with_simultaneously_visible_duplicate_bodies'] for t in traces),
        'repeat_counts': [{'tool': tool, 'classification': classification, 'count': count}
                         for (tool, classification), count in sorted(repeated.items())],
        'cumulative_over_original_decisions': totals,
        'cumulative_redundant_body_bytes_by_tool': dict(by_tool_bytes),
        'gross_body_byte_share_of_reconstructed_live_history': totals['redundant_body_bytes']/totals['live_history_serialized_bytes'],
        'reconstructed_final_histories_exact': len(traces), 'label_noninterference_checks': len(traces),
        'model_calls': 0, 'new_paid_tokens': 0, 'token_savings': None, 'accuracy': None,
        'method': 'At every original assistant decision, replay only original archive removals from source_raw_indices; group visible non-error read-only results by tool, exact arguments and exact output; count all but one copy of each body.',
        'limitations': ['UTF-8 body bytes only; not tokens, billing, safe removal or end-to-end savings.',
            'No compaction/reference protocol implemented; its overhead and behavioral effects are unmeasured.',
            'Serialized live history is reconstructed original message JSON, not an authenticated provider request including schemas.',
            'Archived prior evidence is not a simultaneously visible duplicate; retrieving it again can be necessary.',
            'Counts retain all frozen traces and all decisions, with no answer/score filtering.']}
    for name, expected in sources.items():
        require(digest(Path(name).read_bytes()) == expected, 'Frozen audit input changed: '+name)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [('summary.json', summary), ('traces.json', traces),
                       ('manifest.json', {'sha256': sources, 'all_inputs_rechecked_at_end': True})]:
        with (output/name).open('x') as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=ROOT/'data/concord-longflow-acm-20261026')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/concord-longflow-visible-duplicates-20261026')
    args = parser.parse_args()
    run(args.directory.resolve(), args.output.resolve())
