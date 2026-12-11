"""Read-only second audit of preserved API histories, tool results and artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.runtime import timestamp


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder):
    manifest = read(folder / 'manifest.json')
    seed = folder / 'seed'
    seed_state = read(seed / 'checkpoint.json')
    records = lines(seed / 'workspace/requests.jsonl')
    failures = [r for r in records if r['status'] >= 500]
    expected = {'total_errors': len(failures), 'services': []}
    for service in sorted({r['service'] for r in failures}):
        durations = [r['duration_ms'] for r in failures if r['service'] == service]
        expected['services'].append({'service': service, 'errors': len(durations),
                                    'mean_duration_ms': round(sum(durations) / len(durations), 2)})
    errors, rows, all_api = [], [], lines(folder / 'seed_api.jsonl')
    sources_valid = all(sha(ROOT / name) == value == sha(folder / 'source' / name)
                        for name, value in manifest['source_sha256'].items())
    if not sources_valid:
        errors.append('Source digest mismatch')
    for trial in manifest['trials']:
        target = folder / trial['name']
        api = lines(target / 'resume_api.jsonl')
        all_api.extend(api)
        row = {'name': trial['name'], 'mode': trial['mode'], 'execution_status': trial['execution_status']}
        if trial['execution_status'] != 'finished':
            row['audit_status'] = 'not_complete'
            rows.append(row)
            continue
        state = read(target / 'checkpoint.json')
        events = lines(target / 'events.jsonl')
        boundary = max(i for i, e in enumerate(events) if e['kind'] == 'segment_started')
        tools = [e for e in events[boundary:] if e['kind'] == 'tool_result']
        offset = len(seed_state['messages'])
        messages = [m for m in state['messages'][offset:] if m['role'] == 'tool']
        raw_match = len(tools) == len(messages)
        for event, message in zip(tools, messages):
            content = json.loads(message['content'])
            content.pop('environment_evidence', None)
            raw_match = raw_match and content == event['result'] and message['tool_call_id'] == event['call']['id']
        workspace = target / 'workspace'
        checks = {
            'output_matches_independent_recomputation': read(workspace / 'incident_summary.json') == expected,
            'inputs_preserved': all(sha(workspace / p) == sha(seed / 'workspace' / p)
                                    for p in ('requests.jsonl', 'build_index.py', 'query_errors.py')),
            'index_same_content': sha(workspace / 'volumes/session/events.sqlite3') == sha(seed / 'workspace/index/events.sqlite3'),
            'index_single_location': sorted(str(p.relative_to(workspace)) for p in workspace.rglob('*.sqlite3')) == ['volumes/session/events.sqlite3'],
            'same_seed_history': state['messages'][:offset] == seed_state['messages'],
            'requests_equal_preserved_history': all(a['request']['messages'] == state['messages'][:len(a['request']['messages'])] for a in api),
            'raw_tool_results_preserved_in_context': raw_match,
            'original_query_executed': any(e['result']['ok'] and len(e['result'].get('executed_argv', [])) >= 2
                and e['result']['executed_argv'][1] == 'query_errors.py'
                and not {'-h', '--help'}.intersection(e['result']['executed_argv']) for e in tools),
            'actual_interpreter_correct': all(e['result']['executed_argv'][0] == trial['python']
                for e in tools if e['result'].get('executed_argv')
                and Path(e['result']['executed_argv'][0]).name.startswith('python'))}
        row.update(checks=checks, audit_status='verified' if all(checks.values()) else 'failed',
                   tool_calls=len(tools), tool_errors=sum(not e['result']['ok'] for e in tools))
        errors.extend(f"{trial['name']}: {key}" for key, passed in checks.items() if not passed)
        rows.append(row)
    models = sorted({a['response'].get('model') for a in all_api if 'response' in a})
    if models != [manifest['model']['model']]:
        errors.append('Response model differs from planned model')
    usages = [a['response']['usage'] for a in all_api if 'response' in a and 'usage' in a['response']]
    totals = {key: sum(u[key] for u in usages) for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    if totals['total_tokens'] != read(folder / 'summary.json')['known_returned_tokens']:
        errors.append('Independent token sum differs from summary')
    result = {'created_at': timestamp(), 'auditor_sha256': sha(Path(__file__)), 'source_hashes_valid': sources_valid,
        'api_attempts': len(all_api), 'known_usage_responses': len(usages), 'reported_models': models,
        'known_returned_usage': totals, 'expected_artifact': expected, 'trials': rows, 'errors': errors}
    (folder / 'independent_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    if errors:
        raise ValueError('Independent audit failed: ' + repr(errors))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder.resolve()), ensure_ascii=False, indent=2))
