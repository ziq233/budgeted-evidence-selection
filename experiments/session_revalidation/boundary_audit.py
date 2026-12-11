"""Offline distinction between old-observation validity and pause-time drift.

Real fixed-script tools and the unchanged Recorder generate two versions of the
same artifact before pausing. No model, API client, or configuration is loaded.
"""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3

from experiments.session_revalidation.core import Recorder, revalidate
from experiments.session_revalidation.live_pilot import RecordedTools, hash_bytes, write_json


SCRIPT = """from pathlib import Path
import json
parameter = json.loads(Path('parameter.json').read_text())
Path('result.json').write_text(json.dumps({'value': 10 * parameter['scale']}))
print('Created result.json')
"""
CONDITIONS = ('unchanged_after_pause', 'parameter_changed_after_pause')
SELECTIONS = (('all', 1), ('tail', 1), ('closure', 1), ('closure', 4))


def hashes(root):
    return {str(p.relative_to(root)): hash_bytes(p.read_bytes())
            for p in sorted(root.rglob('*')) if p.is_file()}


def load(path):
    return json.loads(path.read_text())


def observations(index):
    db = sqlite3.connect(index.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        return {
            'events': [{'seq': seq, 'kind': kind, 'facts': json.loads(facts)}
                       for seq, kind, facts in db.execute('SELECT seq,kind,facts FROM events ORDER BY seq')],
            'edges': [list(row) for row in db.execute('SELECT child,parent FROM edges ORDER BY child,parent')],
        }
    finally:
        db.close()


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).parent
    write_json(root / 'protocol.json', {
        'purpose': 'distinguish historical observation inconsistency from drift after pause',
        'conditions': CONDITIONS,
        'selections': [{'policy': policy, 'window': window} for policy, window in SELECTIONS],
        'preparation': 'scale 1; execute producer and read result; edit scale to 2 before pause; execute producer and read result',
        'post_pause_intervention': 'clone identical paused workspace; keep unchanged or edit scale to 3 without rerunning producer',
        'model_calls': 0,
        'failure_policy': 'raise; no retry or fallback',
        'code_sha256': {name: hash_bytes((code / name).read_bytes())
                        for name in ('boundary_audit.py', 'core.py', 'live_pilot.py')},
        'interpretation': 'Changed since recorded observation is not by itself evidence of change after pause.',
    })
    workspace = root / 'seed' / 'workspace'
    workspace.mkdir(parents=True)
    (workspace / 'producer.py').write_text(SCRIPT)
    (workspace / 'parameter.json').write_text(json.dumps({'scale': 1}))
    index = root / 'seed' / 'observations.sqlite3'
    recorder = Recorder(workspace, index)
    executor = RecordedTools(workspace, {'producer.py': hash_bytes(SCRIPT.encode())}, recorder)
    trace = []
    try:
        for scale in (1, 2):
            if scale == 2:
                before = hashes(workspace)
                (workspace / 'parameter.json').write_text(json.dumps({'scale': scale}))
                trace.append({'event': 'explicit_parameter_edit_before_pause', 'scale': scale,
                              'before_workspace_sha256': before, 'after_workspace_sha256': hashes(workspace)})
            for tool, path in (('run_python', 'producer.py'), ('read_file', 'result.json')):
                call = {'function': {'name': tool, 'arguments': json.dumps({'path': path})}}
                result = executor.execute(call)
                trace.append({'event': 'tool', 'scale': scale, 'call': call, 'result': result,
                              'workspace_sha256': hashes(workspace)})
        capture_bytes = recorder.capture_bytes
    finally:
        recorder.close()
    write_json(root / 'trace.json', trace)
    pause = hashes(workspace)
    write_json(root / 'pause.json', {'workspace_sha256': pause, 'index_sha256': hash_bytes(index.read_bytes()),
                                   'recording_bytes': capture_bytes, 'result': load(workspace / 'result.json'),
                                   'parameter': load(workspace / 'parameter.json')})
    write_json(root / 'observations.json', observations(index))
    evidence = []
    for condition in CONDITIONS:
        target = root / condition / 'workspace'
        shutil.copytree(workspace, target)
        if condition == 'parameter_changed_after_pause':
            (target / 'parameter.json').write_text(json.dumps({'scale': 3}))
        before = hashes(target)
        changed = sorted(p for p in pause.keys() | before.keys() if pause.get(p) != before.get(p))
        checks = [revalidate(target, index, policy, window) for policy, window in SELECTIONS]
        after = hashes(target)
        if after != before:
            raise AssertionError('Read-only detector changed the workspace')
        row = {'condition': condition, 'pause_workspace_sha256': pause,
               'resume_workspace_sha256': before, 'after_check_workspace_sha256': after,
               'pause_to_resume_hash_equal': pause == before,
               'actual_changed_paths_after_pause': changed,
               'current_parameter': load(target / 'parameter.json'),
               'current_result': load(target / 'result.json'), 'checks': checks}
        write_json(root / condition / 'evidence.json', row)
        evidence.append(row)
    write_json(root / 'results.json', evidence)
    result = audit(root)
    write_json(root / 'audit.json', result)
    return result


def audit(root):
    protocol, pause, trace = load(root / 'protocol.json'), load(root / 'pause.json'), load(root / 'trace.json')
    workspace, index = root / 'seed' / 'workspace', root / 'seed' / 'observations.sqlite3'
    assert hashes(workspace) == pause['workspace_sha256']
    assert hash_bytes(index.read_bytes()) == pause['index_sha256']
    assert pause['parameter'] == {'scale': 2} and pause['result'] == {'value': 20}
    assert load(workspace / 'parameter.json') == pause['parameter']
    assert load(workspace / 'result.json') == pause['result']
    assert (workspace / 'producer.py').read_text() == SCRIPT
    recorded = observations(index)
    assert recorded == load(root / 'observations.json')
    assert recorded['edges'] == [[2, 1], [4, 3]]
    events = recorded['events']
    calls = [item for item in trace if item['event'] == 'tool']
    assert [item['result']['observation_id'] for item in calls] == [event['seq'] for event in events] == [1, 2, 3, 4]
    assert [item['call']['function']['name'] for item in calls] == ['run_python', 'read_file'] * 2
    assert [item['scale'] for item in calls] == [1, 1, 2, 2]
    assert [json.loads(item['result']['content']) for item in calls if item['call']['function']['name'] == 'read_file'] == [{'value': 10}, {'value': 20}]
    assert all(item['result']['ok'] for item in calls)
    assert all(item['result']['exit_code'] == 0 for item in calls if item['call']['function']['name'] == 'run_python')
    edit = [item for item in trace if item['event'] == 'explicit_parameter_edit_before_pause']
    assert len(edit) == 1 and edit[0]['scale'] == 2
    assert edit[0]['before_workspace_sha256'] == calls[1]['workspace_sha256']
    assert sorted(p for p, h in edit[0]['after_workspace_sha256'].items()
                  if edit[0]['before_workspace_sha256'][p] != h) == ['parameter.json']
    assert calls[-1]['workspace_sha256'] == pause['workspace_sha256']
    assert events[0]['facts']['parameter.json']['sha256'] == hash_bytes(json.dumps({'scale': 1}).encode())
    assert events[2]['facts']['parameter.json']['sha256'] == pause['workspace_sha256']['parameter.json']
    assert events[0]['facts']['result.json']['sha256'] == hash_bytes(json.dumps({'value': 10}).encode())
    assert events[2]['facts']['result.json']['sha256'] == pause['workspace_sha256']['result.json']
    rows = load(root / 'results.json')
    assert [row['condition'] for row in rows] == list(CONDITIONS)
    for row in rows:
        condition = row['condition']
        assert row == load(root / condition / 'evidence.json')
        current = hashes(root / condition / 'workspace')
        assert current == row['resume_workspace_sha256'] == row['after_check_workspace_sha256']
        assert row['pause_workspace_sha256'] == pause['workspace_sha256']
        changed = sorted(p for p in current.keys() | pause['workspace_sha256'].keys()
                         if current.get(p) != pause['workspace_sha256'].get(p))
        assert changed == row['actual_changed_paths_after_pause']
        assert row['pause_to_resume_hash_equal'] == (not changed)
        assert row['current_parameter'] == load(root / condition / 'workspace' / 'parameter.json')
        assert row['current_result'] == load(root / condition / 'workspace' / 'result.json') == {'value': 20}
        assert len(row['checks']) == len(SELECTIONS)
        for old, (policy, window) in zip(row['checks'], SELECTIONS):
            fresh = revalidate(root / condition / 'workspace', index, policy, window)
            assert {k: v for k, v in old.items() if k != 'elapsed_ms'} == {k: v for k, v in fresh.items() if k != 'elapsed_ms'}
    unchanged, changed = rows
    assert unchanged['actual_changed_paths_after_pause'] == []
    assert changed['actual_changed_paths_after_pause'] == ['parameter.json']
    assert unchanged['current_parameter'] == {'scale': 2}
    assert changed['current_parameter'] == {'scale': 3}
    old_all, old_tail, latest_closure, wide_closure = unchanged['checks']
    assert old_all['changed_paths'] == wide_closure['changed_paths'] == ['parameter.json', 'result.json']
    assert old_all['affected_ids'] == wide_closure['affected_ids'] == [1, 2]
    assert old_tail['changed_paths'] == latest_closure['changed_paths'] == []
    assert latest_closure['selected_ids'] == [3, 4]
    assert changed['checks'][1]['changed_paths'] == []
    assert changed['checks'][2]['changed_paths'] == ['parameter.json']
    assert changed['checks'][2]['affected_ids'] == [3, 4]
    assert protocol['model_calls'] == 0
    return {
        'status': 'audit_passed', 'model_calls': 0, 'tool_calls_during_preparation': len(calls),
        'seed_preserved': True, 'detector_read_only': True,
        'unchanged_after_pause': {
            'pause_to_resume_hash_equal': True,
            'actual_changed_paths_after_pause': [],
            'all_changed_paths_relative_to_old_observations': old_all['changed_paths'],
            'all_affected_observation_ids': old_all['affected_ids'],
            'latest_closure_changed_paths': [],
        },
        'changed_after_pause': {
            'actual_changed_paths_after_pause': ['parameter.json'],
            'latest_tail_changed_paths': [],
            'latest_closure_changed_paths': ['parameter.json'],
            'latest_closure_affected_observation_ids': [3, 4],
        },
        'interpretation': 'The broad detector correctly identifies obsolete earlier observations even with no post-pause drift. These notifications must not be labeled evidence of a change during the absence. Latest-result dependency selection avoids the obsolete version here and detects the actual post-pause input change.',
        'limitations': ['authored four-tool trace, no model trajectory or token measurement',
                        'one changing parameter and one repeatedly generated artifact',
                        'no claim that broader-window historical invalidation is inherently a bug',
                        'latest-root selection is illustrative, not a general solution to active-goal selection'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    result = audit(args.output.resolve()) if args.audit_only else run(args.output.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
