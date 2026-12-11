"""Read-only audit of changed-file evidence opportunities in saved continuations.

Uses only the standard library and saved task artifacts. No provider/configuration
module is imported. A matching read is an opportunity observation, not a claim
that injecting its body would eliminate the request or improve total tokens.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path


COHORTS = {
    'budget': ('session-revalidation-budget-live-20261010', 'main_a_changed'),
    'refresh': ('session-revalidation-refresh-20261010', 'calibration_changed'),
    'branched': ('session-revalidation-branched-20261010', 'main_a_changed'),
}
FINAL_PATHS = {'final_results.json', 'report.md'}


def written_paths(source):
    """Recognize only the literal Path(...).write_* form in these fixed scripts."""
    outputs = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {'write_text', 'write_bytes'}):
            continue
        value = node.func.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == 'Path' and len(value.args) == 1
                and not value.keywords and isinstance(value.args[0], ast.Constant)
                and isinstance(value.args[0].value, str)):
            raise ValueError('Unsupported write shape in fixed audit fixture')
        outputs.add(value.args[0].value)
    if not outputs:
        raise ValueError('No recognized output in fixed audit fixture script')
    return sorted(outputs)


def analyse(project):
    project = Path(project).resolve()
    sources = {}

    def raw(path):
        data = path.read_bytes()
        name = str(path.relative_to(project))
        digest = hashlib.sha256(data).hexdigest()
        if name in sources and sources[name] != digest:
            raise ValueError('Source changed between reads: ' + name)
        sources[name] = digest
        return data

    def load(path):
        return json.loads(raw(path))

    trials = []
    for cohort, (directory, condition) in COHORTS.items():
        root = project / 'runs' / directory
        results = load(root / 'results.json')
        selected = [row for row in results
                    if row['condition'] == condition and row['policy'] in {'all', 'closure'}]
        if not selected or {row['policy'] for row in selected} != {'all', 'closure'}:
            raise ValueError('Expected both all and closure in selected condition')
        for row in selected:
            folder = root / row['trial']
            check = load(folder / 'check.json')
            initial = load(folder / 'initial_messages.json')
            state = load(folder / 'state.json')
            initial_hashes = load(folder / 'initial_workspace_sha256.json')
            assert state['status'] == 'finished'
            assert state['messages'][:len(initial)] == initial
            assert initial[-1]['content'].endswith(check['notice'])
            assert check['policy'] == row['policy']
            changes = set(check['changed_paths'])
            assert changes and changes <= set(check['selected_paths'])
            if 'changed_paths' in row:
                assert row['changed_paths'] == check['changed_paths']
            produced, pending, actions, reads = {}, {}, [], []
            request_number = 0
            saw_execution = False
            for offset, message in enumerate(state['messages'][len(initial):]):
                position = len(initial) + offset
                if message['role'] == 'assistant':
                    assert not pending
                    request_number += 1
                    for call in message.get('tool_calls') or []:
                        assert call['id'] not in pending
                        arguments = json.loads(call['function']['arguments'])
                        assert set(arguments) == {'path'} and isinstance(arguments['path'], str)
                        pending[call['id']] = {
                            'name': call['function']['name'], 'path': arguments['path'],
                            'assistant_message_index': position,
                            'model_request_ordinal': request_number,
                        }
                elif message['role'] == 'tool':
                    call = pending.pop(message['tool_call_id'])
                    result = json.loads(message['content'])
                    assert result['ok'] is True
                    action = {**call, 'tool_message_index': position,
                              'observation_id': result['observation_id'],
                              'tool_ordinal': len(actions) + 1}
                    if call['name'] == 'run_python':
                        assert result['exit_code'] == 0
                        source_path = folder / 'workspace' / call['path']
                        source = raw(source_path)
                        assert hashlib.sha256(source).hexdigest() == initial_hashes[call['path']]
                        outputs = written_paths(source.decode())
                        action['recorded_successful_script_literal_outputs'] = outputs
                        produced.update({path: action['tool_ordinal'] for path in outputs})
                        saw_execution = True
                    elif call['name'] == 'read_file':
                        assert isinstance(result['content'], str)
                        body = result['content'].encode()
                        path = call['path']
                        changed_match = path in changes
                        generated_before = path in produced
                        if changed_match:
                            assert hashlib.sha256(body).hexdigest() == initial_hashes[path]
                        category = ('changed_input_evidence' if changed_match
                                    else 'final_artifact_after_execution' if generated_before and path in FINAL_PATHS
                                    else 'intermediate_artifact_after_execution' if generated_before
                                    else 'other_unmatched_read')
                        read = {**action, 'body_utf8_bytes': len(body),
                                'body_sha256': hashlib.sha256(body).hexdigest(),
                                'matches_detector_changed_path': changed_match,
                                'before_first_resume_script': not saw_execution,
                                'category': category,
                                'earlier_resume_producer_tool_ordinal': produced.get(path)}
                        reads.append(read)
                        action.update({key: read[key] for key in
                                       ('body_utf8_bytes', 'matches_detector_changed_path', 'category')})
                    else:
                        raise ValueError('Unsupported saved tool: ' + call['name'])
                    actions.append(action)
                else:
                    raise ValueError('Unexpected message role during continuation')
            assert not pending and request_number == state['model_calls'] == row['model_calls']
            if 'actions' in row:
                assert [{'name': a['name'], 'path': a['path']} for a in actions] == row['actions']
            matches = [r for r in reads if r['matches_detector_changed_path']]
            trial = {'cohort': cohort, 'trial': row['trial'], 'condition': condition,
                     'policy': row['policy'], 'correct': row['correct'],
                     'folder': str(folder.relative_to(project)),
                     'initial_message_count': len(initial), 'changed_paths': sorted(changes),
                     'resume_model_requests': request_number, 'resume_tool_calls': len(actions),
                     'read_file_calls': len(reads), 'changed_path_read_calls': len(matches),
                     'changed_path_read_utf8_bytes': sum(r['body_utf8_bytes'] for r in matches),
                     'changed_path_reads_before_first_script': sum(r['before_first_resume_script'] for r in matches),
                     'final_artifact_read_calls': sum(r['category'] == 'final_artifact_after_execution' for r in reads),
                     'intermediate_artifact_read_calls': sum(r['category'] == 'intermediate_artifact_after_execution' for r in reads),
                     'other_unmatched_read_calls': sum(r['category'] == 'other_unmatched_read' for r in reads),
                     'actions': actions, 'reads': reads}
            assert (trial['changed_path_read_calls'] + trial['final_artifact_read_calls']
                    + trial['intermediate_artifact_read_calls'] + trial['other_unmatched_read_calls']
                    == trial['read_file_calls'])
            trials.append(trial)
    keys = ('resume_model_requests', 'resume_tool_calls', 'read_file_calls',
            'changed_path_read_calls', 'changed_path_read_utf8_bytes',
            'changed_path_reads_before_first_script', 'final_artifact_read_calls',
            'intermediate_artifact_read_calls', 'other_unmatched_read_calls')
    summaries = []
    for cohort in COHORTS:
        subset = [t for t in trials if t['cohort'] == cohort]
        summaries.append({'cohort': cohort, 'trials': len(subset),
                          'trials_with_changed_path_reads': sum(t['changed_path_read_calls'] > 0 for t in subset),
                          **{key: sum(t[key] for t in subset) for key in keys}})
    after = {name: hashlib.sha256((project / name).read_bytes()).hexdigest() for name in sources}
    assert after == sources
    return {'model_calls': 0,
            'scope': 'Saved main-related-change continuations using all/closure; cohort counts remain separate.',
            'classification': 'Exact tool path match to saved detector changed_paths; other reads classified using literal output paths of successfully executed, unchanged fixed scripts.',
            'limitation': 'An observed confirmation read is a possible evidence-injection target, not proof it would disappear or reduce cumulative tokens. Script output classification is limited to these fixed fixtures.',
            'source_files_read_and_preserved': len(sources), 'source_sha256_before': sources,
            'source_sha256_after': after, 'source_files_unchanged': True,
            'cohorts': summaries, 'trials': trials}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyse(args.project)
    with args.output.open('x') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps({'model_calls': 0, 'cohorts': report['cohorts'],
                      'source_files_read_and_preserved': report['source_files_read_and_preserved']},
                     ensure_ascii=False, indent=2))
