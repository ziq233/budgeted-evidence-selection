"""Reconcile saved provider usage without model calls or tokenizer estimates."""
import argparse
import hashlib
import json
from pathlib import Path


COHORTS = {
    'budget': 'session-revalidation-budget-live-20261010',
    'refresh': 'session-revalidation-refresh-20261010',
    'branched': 'session-revalidation-branched-20261010',
}


def reread_opportunity(messages, resume_start, injected_contents):
    """Count full read_file body matches and explicit initial injections separately."""
    pending, seen, examples = {}, {}, []
    count = body_bytes = max_body_bytes = 0
    injected_matches = injected_match_bytes = 0
    for pos, message in enumerate(messages):
        if message['role'] == 'assistant':
            for call in message.get('tool_calls') or []:
                assert call['id'] not in pending
                pending[call['id']] = call['function']
        if message['role'] != 'tool':
            continue
        call = pending.pop(message['tool_call_id'])
        if call['name'] != 'read_file':
            continue
        path = json.loads(call['arguments'])['path']
        result = json.loads(message['content'])
        assert result['ok'] and isinstance(result['content'], str)
        body = result['content']; size = len(body.encode())
        key = (path, body)
        if pos >= resume_start:
            count += 1; body_bytes += size; max_body_bytes = max(max_body_bytes, size)
            if path in injected_contents and body == injected_contents[path]:
                injected_matches += 1; injected_match_bytes += size
            if key in seen:
                examples.append({'path': path, 'body_utf8_bytes': size,
                                 'old_message_index': seen[key]['message_index'],
                                 'old_observation_id': seen[key]['observation_id'],
                                 'new_message_index': pos, 'new_observation_id': result['observation_id']})
        if key not in seen:
            seen[key] = {'message_index': pos, 'observation_id': result['observation_id']}
    assert not pending
    return {'read_file_calls': count, 'body_utf8_bytes': body_bytes,
            'largest_body_utf8_bytes': max_body_bytes, 'reusable_calls': len(examples),
            'reusable_body_utf8_bytes': sum(x['body_utf8_bytes'] for x in examples), 'examples': examples,
            'injected_file_count': len(injected_contents),
            'injected_body_utf8_bytes': sum(len(body.encode()) for body in injected_contents.values()),
            'injected_body_matching_calls': injected_matches,
            'injected_body_matching_utf8_bytes': injected_match_bytes}


def analyse(project):
    source_hashes = {}

    def read(path, lines=False):
        data = path.read_bytes()
        source_hashes[str(path.relative_to(project))] = hashlib.sha256(data).hexdigest()
        return [json.loads(s) for s in data.decode().splitlines()] if lines else json.loads(data)

    totals, trials, identical_inputs = [], [], []
    for cohort, name in COHORTS.items():
        root = project / 'runs' / name
        rows = read(root / 'results.json')
        cohort_trials, groups = [], {}
        for row in rows:
            folder = root / row['trial']
            responses = read(folder / 'responses.jsonl', True)
            requests = read(folder / 'requests.jsonl', True)
            state = read(folder / 'state.json')
            initial = read(folder / 'initial_messages.json')
            injected = {}
            if row['policy'] == 'full_refresh':
                check = read(folder / 'check.json')
                header = ('Current UTF-8 file contents from all recorded file observations. '
                          'Files outside this recorded scope remain unchecked.\n')
                assert check['notice'].startswith(header)
                assert initial[-1]['content'].endswith(check['notice'])
                injected = json.loads(check['notice'][len(header):])
                assert all(isinstance(body, str) for body in injected.values())
                assert set(injected) == set(check['selected_paths'])
                assert len(injected) == check['checked_files']
                assert sum(len(body.encode()) for body in injected.values()) == check['read_bytes']
            assert state['status'] == 'finished'
            assert state['messages'][:len(initial)] == initial
            assert len(requests) == len(responses) == state['model_calls'] == row['model_calls']
            cursor, p, o, cached = len(initial), 0, 0, 0
            for request, response in zip(requests, responses):
                body = response['response']
                u = body['usage']
                # Missing cache metadata is an error, never silently treated as 0.
                c = u['prompt_tokens_details']['cached_tokens']
                assert all(type(u[k]) is int and u[k] >= 0 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
                assert type(c) is int and 0 <= c <= u['prompt_tokens']
                assert u['prompt_tokens'] + u['completion_tokens'] == u['total_tokens']
                digest = hashlib.sha256(json.dumps(state['messages'][:cursor], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                assert digest == request['messages_sha256'] and cursor == request['message_count']
                msg = body['choices'][0]['message']
                assert msg == state['messages'][cursor]
                cursor += 1 + len(msg.get('tool_calls') or [])
                p += u['prompt_tokens']; o += u['completion_tokens']; cached += c
            assert cursor == len(state['messages'])
            assert {'prompt_tokens': p, 'completion_tokens': o, 'total_tokens': p + o} == state['usage'] == row['usage']
            first = responses[0]['response']['usage']['prompt_tokens']
            fixed_equivalent = first * len(responses)
            trial = {'cohort': cohort, 'trial': row['trial'], 'condition': row['condition'], 'policy': row['policy'],
                     'replicate': row.get('replicate'), 'correct': row['correct'],
                     'requests': len(responses), 'prompt_tokens': p, 'completion_tokens': o,
                     'total_tokens': p + o, 'cached_prompt_tokens_included': cached,
                     'uncached_prompt_tokens': p - cached, 'first_request_prompt_tokens': first,
                     'first_request_equivalent_repeated_term': fixed_equivalent,
                     'growth_over_first_request_equivalent': p - fixed_equivalent,
                     'read_reuse_opportunity': reread_opportunity(state['messages'], len(initial), injected)}
            cohort_trials.append(trial); trials.append(trial)
            groups.setdefault(requests[0]['messages_sha256'], []).append(trial)
        keys = ('requests', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_prompt_tokens_included',
                'uncached_prompt_tokens', 'first_request_equivalent_repeated_term', 'growth_over_first_request_equivalent')
        total = {'cohort': cohort, 'trials': len(cohort_trials),
                 **{k: sum(t[k] for t in cohort_trials) for k in keys}}
        total['prompt_fraction_of_total'] = total['prompt_tokens'] / total['total_tokens']
        total['first_request_equivalent_fraction_of_prompt'] = total['first_request_equivalent_repeated_term'] / total['prompt_tokens']
        total['read_reuse_opportunity'] = {k: sum(t['read_reuse_opportunity'][k] for t in cohort_trials)
                                          for k in ('read_file_calls', 'body_utf8_bytes', 'reusable_calls', 'reusable_body_utf8_bytes',
                                                    'injected_file_count', 'injected_body_utf8_bytes',
                                                    'injected_body_matching_calls', 'injected_body_matching_utf8_bytes')}
        total['read_reuse_opportunity']['largest_body_utf8_bytes'] = max(t['read_reuse_opportunity']['largest_body_utf8_bytes'] for t in cohort_trials)
        assert total['first_request_equivalent_repeated_term'] + total['growth_over_first_request_equivalent'] == total['prompt_tokens']
        totals.append(total)
        identical_inputs.extend({'cohort': cohort, 'initial_messages_sha256': digest,
                                 'trials': [t['trial'] for t in group],
                                 'requests': [t['requests'] for t in group],
                                 'total_tokens': [t['total_tokens'] for t in group]}
                                for digest, group in groups.items() if len(group) > 1)
    assert all(hashlib.sha256((project / path).read_bytes()).hexdigest() == digest for path, digest in source_hashes.items())
    return {'model_calls': 0, 'scope': 'continuations only, excluding preparation; three cohorts not pooled as one experiment',
            'accounting_identity': 'sum(P_i) = R * P_1 + sum(P_i - P_1)',
            'interpretation': 'R*P_1 includes system, tools, original history, and evidence; not an isolated history token estimate or a causal savings estimate',
            'tokenizer_estimates_used': False, 'cache_is_included_in_prompt_and_total': True,
            'source_files_read_and_preserved': len(source_hashes), 'source_sha256': source_hashes,
            'cohorts': totals, 'trials': trials, 'identical_initial_message_groups': identical_inputs}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyse(args.project.resolve())
    with args.output.open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps({'model_calls': 0, 'cohorts': result['cohorts'],
                      'source_files_read_and_preserved': result['source_files_read_and_preserved']}, ensure_ascii=False, indent=2))
