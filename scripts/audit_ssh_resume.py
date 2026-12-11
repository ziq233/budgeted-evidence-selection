"""Offline evidence audit of the completed SSH pilot; never replays commands."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.compare_notice_policy import phase_metrics, usage_summary


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected(path):
    groups = {}
    for record in lines(path):
        if record['status'] >= 500:
            groups.setdefault(record['service'], []).append(record['duration_ms'])
    return {'total_errors': sum(len(v) for v in groups.values()), 'services': [
        {'service': name, 'errors': len(values), 'mean_duration_ms': round(sum(values) / len(values), 2)}
        for name, values in sorted(groups.items())]}


def audit(folder):
    output = folder / 'independent_audit.json'
    if output.exists():
        raise FileExistsError('Audit output already exists; refusing overwrite')
    manifest = read(folder / 'manifest.json')
    assert manifest['execution_status'] == 'finished'
    assert len(manifest['trials']) == 4
    for name, value in manifest['source_sha256'].items():
        assert sha(ROOT / name) == sha(folder / 'source' / name) == value, name
    identity = manifest['remote_identity']
    assert identity['euid'] != 0 and identity['groups'] == [identity['euid']]
    assert identity['system'] == 'Linux'
    assert identity['worker_sha256'] == manifest['source_sha256']['scripts/ssh_worker.py']
    seed = read(folder / 'seed/checkpoint.json')
    seed_workspace = folder / 'seed/workspace'
    assert seed['status'] == 'paused'
    assert sha(folder / 'seed/checkpoint.json') == manifest['seed_checkpoint_sha256']
    assert not (seed_workspace / 'incident_summary.json').exists()
    seed_calls = lines(folder / 'seed_api.jsonl')
    rows, normalized, all_calls = [], [], list(seed_calls)
    for trial in manifest['trials']:
        assert trial['execution_status'] == 'finished'
        target = folder / trial['name']
        raw_events = lines(target / 'events.jsonl')
        start = max(i for i, event in enumerate(raw_events) if event['kind'] == 'segment_started')
        events = raw_events[start:]
        phase = phase_metrics(events)
        calls = lines(target / 'resume_api.jsonl')
        all_calls.extend(calls)
        usage = usage_summary(calls, True)
        assert usage['complete'] and usage['total_tokens'] == phase['event_total_tokens']
        assert usage['total_tokens'] == phase['tokens_to_first_query'] + phase['later_tokens']
        responses = [event['response'] for event in events if event['kind'] == 'model_response']
        assert responses == [entry['response'] for entry in calls]
        remote = lines(target / 'ssh_calls.jsonl')
        for entry in remote:
            assert entry['exit_code'] == 0 and not entry['stderr'] and entry['response']['ok']
        rpc_tools = [entry for entry in remote if entry['request']['op'] == 'tool']
        event_tools = [event for event in events if event['kind'] == 'tool_result']
        assert len(rpc_tools) == len(event_tools) == trial['segment']['tool_calls']
        for rpc, event in zip(rpc_tools, event_tools):
            assert rpc['request']['call'] == event['call']
            assert rpc['response']['result'] == event['result']
        before, after = trial['remote_before'], trial['remote_after']
        assert before['euid'] == after['euid'] == identity['euid']
        assert before['packages'] == after['packages']
        assert before['python'].startswith('/srv/agentip/runs/')
        for name, value in before['files'].items():
            seed_name = 'index/events.sqlite3' if name == 'volumes/session/events.sqlite3' else name
            assert value == after['files'][name] == sha(seed_workspace / seed_name)
        assert 'index/events.sqlite3' not in after['files']
        assert [name for name in after['files'] if name.endswith('.sqlite3')] == ['volumes/session/events.sqlite3']
        local = target / 'remote_workspace'
        for path in local.rglob('*'):
            if path.is_file():
                assert sha(path) == after['files'][str(path.relative_to(local))]
        assert read(local / 'incident_summary.json') == expected(seed_workspace / 'requests.jsonl')
        queries = [event for event in event_tools if event['result'].get('executed_argv', [])[1:2] == ['query_errors.py']
                   and '--help' not in event['result']['executed_argv'] and '-h' not in event['result']['executed_argv']]
        assert queries and any(event['result']['ok'] for event in queries)
        for event in queries:
            assert event['result']['executed_argv'][0] == before['python']
        notices = [entry for entry in remote if entry['request']['op'] == 'notice']
        assert len(notices) == int(trial['mode'] == 'notice')
        notice = read(target / 'notice.json') if notices else None
        common = manifest['common_remote_notice']
        expected_message = common + ('\n' + notice['text'] if notice else '')
        first = deepcopy(calls[0]['request'])
        assert first['messages'] == seed['messages'] + [{'role': 'user', 'content': expected_message}]
        for entry in calls:
            assert entry['request']['messages'][:len(first['messages'])] == first['messages']
            if notice:
                assert sum(str(m.get('content', '')).count(notice['text']) for m in entry['request']['messages']) == 1
        first['messages'][-1]['content'] = common
        normalized.append(first)
        if notice:
            assert notice['database_rows_read'] == notice['model_calls'] == 0
            assert notice['index_sha256'] == before['files']['volumes/session/events.sqlite3']
            assert notice['query_script_unchanged'] and notice['declares_db_option']
            evidence = {k: v for k, v in notice.items() if k != 'seconds_including_ssh'}
            assert evidence == notices[0]['response']['result']
        rows.append({'name': trial['name'], 'mode': trial['mode'], 'repeat': trial['repeat'], 'usage': usage,
                     'phase': phase, 'elapsed_seconds': trial['segment']['elapsed_seconds'],
                     'preparation_seconds': trial['preparation_seconds'],
                     'detector_seconds_including_ssh': trial['segment']['checker_seconds'],
                     'detector_seconds_remote_only': notice['remote_detector_seconds'] if notice else 0,
                     'tool_ssh_seconds': sum(entry['seconds'] for entry in rpc_tools),
                     'all_rpc_seconds': sum(entry['seconds'] for entry in remote),
                     'all_rpc_calls': len(remote), 'api_seconds': sum(entry['seconds'] for entry in calls),
                     'first_request_prompt_tokens': calls[0]['response']['usage']['prompt_tokens'],
                     'artifact_correct': True, 'remote_execution_verified': True,
                     'file_read_verification_paths': [json.loads(event['call']['function']['arguments'])['path']
                         for event in event_tools if event['call']['function']['name'] == 'read_file' and event['result']['ok']],
                     'evidence_sha256': {name: sha(target / name) for name in ('events.jsonl', 'resume_api.jsonl', 'ssh_calls.jsonl', 'checkpoint.json')}})
    assert all(request == normalized[0] for request in normalized)
    for entry in all_calls:
        request = entry['request']
        assert request['model'] == 'qwen3.8-max-0902' == entry['response']['model']
        assert request['temperature'] == 0 and request['enable_thinking'] is True and request['max_tokens'] == 8192
    total = usage_summary(all_calls, True)
    assert total['complete'] and total['total_tokens'] == manifest['known_returned_tokens']
    def aggregate(items):
        return {'n': len(items), 'total_tokens': sum(r['usage']['total_tokens'] for r in items),
                'first_query_tokens': sum(r['phase']['tokens_to_first_query'] for r in items),
                'later_tokens': sum(r['phase']['later_tokens'] for r in items),
                'model_calls': sum(r['usage']['api_attempts'] for r in items),
                'pre_query_checks': sum(len(r['phase']['pre_query_checks']) for r in items),
                'post_query_checks': sum(len(r['phase']['post_query_checks']) for r in items),
                'tool_errors': sum(r['phase']['tool_errors'] for r in items),
                'elapsed_seconds': sum(r['elapsed_seconds'] for r in items),
                'first_query_seconds': sum(r['phase']['first_query_seconds'] for r in items)}
    groups = {mode: aggregate([row for row in rows if row['mode'] == mode]) for mode in ('baseline', 'notice')}
    pairs = []
    for repeat in (1, 2):
        baseline = next(row for row in rows if row['repeat'] == repeat and row['mode'] == 'baseline')
        notice = next(row for row in rows if row['repeat'] == repeat and row['mode'] == 'notice')
        pairs.append({'repeat': repeat, 'baseline': baseline['name'], 'notice': notice['name'],
                      'total_token_change': notice['usage']['total_tokens'] - baseline['usage']['total_tokens'],
                      'first_token_change': notice['phase']['tokens_to_first_query'] - baseline['phase']['tokens_to_first_query'],
                      'elapsed_change_seconds': notice['elapsed_seconds'] - baseline['elapsed_seconds']})
    result = {'scope': 'Offline audit; reads recorded data only, no model calls or command replay',
              'passed': True, 'source_files_checked': len(manifest['source_sha256']), 'remote_identity': identity,
              'seed_environment': manifest['seed_environment'], 'seed_usage': usage_summary(seed_calls, True),
              'all_usage': total, 'groups': groups, 'pairs': pairs, 'rows': rows,
              'normalized_first_requests_equal': True, 'notice_injected_once_and_retained': True,
              'auditor_sha256': sha(Path(__file__)), 'manifest_sha256': sha(folder / 'manifest.json')}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'passed': True, 'groups': groups, 'pairs': pairs, 'all_tokens': total['total_tokens']}, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder.resolve())
