"""Offline cross-workflow coverage checks; no model, API, or token estimates.

All histories contain real synthetic tool executions but are explicitly scripted.
The 24 cases are coverage conditions, not 24 independent research tasks. Mutation
labels are used only for independent evaluation after the common guard runs.
"""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.session_revalidation import core, resume_guard as guard
from experiments.session_revalidation import resume_scenarios as scenarios
from experiments.session_revalidation.general_resume_pilot import build_seed, code_hashes
from experiments.session_revalidation.live_pilot import RecordedTools, write_json
from experiments.session_revalidation.warning_ablation import tree_hashes


DEFAULT_OUTPUT = Path('runs/session-revalidation-general-offline-20261011')


def _code_hashes():
    result = code_hashes()
    path = Path(__file__).resolve()
    result['experiments/session_revalidation/general_resume_benchmark.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _facts(workspace, names):
    facts, size = {}, 0
    for name in names:
        path = workspace / name
        if not path.exists():
            facts[name] = {'exists': False}
        else:
            raw = path.read_bytes()
            size += len(raw)
            facts[name] = {'exists': True, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    return facts, size


def run(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    initial_code = _code_hashes()
    protocol = {
        'design': 'Offline coverage and evidence-integrity checks for one common resume guard',
        'scenarios': list(scenarios.SCENARIOS), 'conditions': list(scenarios.CONDITIONS),
        'render_policies': list(guard.POLICIES), 'cases': 24,
        'history_origin': 'Controlled scripted standard tool calls actually executed in isolated synthetic workspaces; not naturally generated model trajectories',
        'scope': {'file_budget': 128, 'window': 4, 'include_recent': True,
                  'goals': ['prepared.json'], 'watch_paths': ['publish.py', 'style.txt'],
                  'content_limit': 4096},
        'old_scope_controls': ['tail:4', 'closure:4'],
        'zero_api': 'Calls build_seed, file tools, guard.capture/check/render, and direct local assertions only; no model client is constructed and no configuration is loaded.',
        'model_calls': 0, 'provider_tokens': 0,
        'measurements': ['declared-drift coverage', 'affected main producer', 'explicit missing-file tombstone',
                         'watch coverage', 'reusable observation identities', 'UTF-8 rendering bytes',
                         'workspace and index bytes charged by capture and check'],
        'not_measured': 'No language-model task completion, provider tokens, money, or cross-task statistical significance is inferred from this offline benchmark.',
        'cost_scope': 'Guard counters cover declared capture/check work. Benchmark fixture execution, raw filesystem integrity hashes, independent fact audits, and old-control checks are separate overhead.',
        'failure_policy': 'Unexpected error persists failure.json and halts; no replacement cases, retries, truncation, or policy substitution.',
        'code_sha256': initial_code,
    }
    write_json(root / 'protocol.json', protocol)
    rows, active = [], None
    try:
        for scenario in scenarios.SCENARIOS:
            for condition in scenarios.CONDITIONS:
                active = scenario + '__' + condition
                folder = root / 'cases' / active
                spec, messages, checkpoint = build_seed(folder, scenario)
                workspace, index = folder / 'workspace', folder / 'observations.sqlite3'
                initial_workspace = tree_hashes(workspace)
                index_hash = hashlib.sha256(index.read_bytes()).hexdigest()
                baseline = scenarios.expected(workspace, scenario)
                mutation = scenarios.mutate(workspace, scenario, condition)
                after_drift = tree_hashes(workspace)
                actual_drift = sorted(path for path in set(initial_workspace) | set(after_drift)
                                      if initial_workspace.get(path) != after_drift.get(path))
                _require(actual_drift == ([] if mutation is None else [mutation]), 'Mutation escaped its one declared fixture path')
                write_json(folder / 'mutation.json', {'condition': condition, 'path': mutation,
                    'initial_workspace_sha256': initial_workspace, 'after_drift_workspace_sha256': after_drift})
                bundle = guard.check(workspace, index, messages, checkpoint, content_limit=4096)
                write_json(folder / 'bundle.json', bundle)
                rendered = {}
                for policy in guard.POLICIES:
                    content = guard.render(bundle, policy)
                    (folder / ('render_' + policy + '.txt')).write_text(content, encoding='utf-8')
                    rendered[policy] = {'utf8_bytes': len(content.encode('utf-8')),
                                        'sha256': hashlib.sha256(content.encode('utf-8')).hexdigest()}
                _require(bundle['model_calls'] == checkpoint['model_calls'] == 0, 'Offline guard called a model')
                _require(bundle['changed_since_pause'] == actual_drift, 'Declared drift was missed or an extra drift was invented')
                _require(set(spec['tracked_inputs']) <= set(bundle['selected_paths']), 'Recorded main source input left the guard scope')
                _require(set(spec['watch_paths']) <= set(bundle['selected_paths']), 'Declared future input left the guard scope')
                _require(set(spec['watch_paths']).isdisjoint(bundle['observation_selected_paths']), 'Future watch was falsely claimed to be a recorded observation')
                _require(bundle['affected_at_pause_ids'] == [], 'Fresh scripted seed is already stale')
                goal_ids = set(bundle['goal_seed_ids'])
                _require(goal_ids.isdisjoint(bundle['tail_seed_ids']), 'Main producer did not leave the last-four observation window')
                independent_facts, audit_bytes = _facts(workspace, bundle['selected_paths'])
                _require(bundle['current_facts'] == independent_facts, 'Guard current facts differ from independent file reads')
                for item in bundle['changed_file_contents']:
                    fact = independent_facts[item['path']]
                    _require({key: item[key] for key in fact} == fact, 'Evidence fingerprint differs from current file')
                    if fact['exists']:
                        _require(item['content'].encode('utf-8') == (workspace / item['path']).read_bytes(), 'Visible current body differs from current bytes')
                    else:
                        _require('content' not in item, 'Missing-file tombstone invented a body')
                controls, expected_error = {}, None
                if condition == 'main_changed':
                    _require(bundle['goal_affected_ids'] == sorted(goal_ids), 'Changed main source did not invalidate main producer')
                    _require(scenarios.expected(workspace, scenario) != baseline, 'Declared main mutation did not change task semantics')
                    for policy in ('tail', 'closure'):
                        result = core.revalidate(workspace, index, policy, window=4)
                        _require(result['changed_paths'] == [], 'Tail control unexpectedly reached the displaced main branch')
                        controls[policy] = result
                    write_json(folder / 'old_scope_controls.json', controls)
                elif condition == 'archive_changed':
                    _require(bundle['goal_affected_ids'] == [], 'Independent archival drift invalidated the main goal')
                    _require(scenarios.expected(workspace, scenario) == baseline, 'Independent archival drift changed the main task oracle')
                    _require(bool(bundle['affected_ids']), 'Observed archival drift was not represented')
                elif condition == 'watch_changed':
                    _require(bundle['watch_changed_paths'] == ['style.txt'], 'Future style drift was not found by the watch')
                    _require(bundle['historical_changed_paths'] == [], 'Unobserved future style was incorrectly labelled as historical evidence')
                    _require(bundle['goal_affected_ids'] == [], 'Future publication style incorrectly invalidated prepared main computation')
                elif condition == 'deleted_input':
                    _require(bundle['goal_affected_ids'] == sorted(goal_ids), 'Missing main input did not invalidate the goal')
                    _require(bundle['changed_file_contents'] == [{'path': mutation, 'exists': False}], 'Missing main input lacks an exact tombstone')
                elif condition == 'changed_script':
                    _require(bundle['goal_affected_ids'] == sorted(goal_ids), 'Changed source code did not invalidate its producer')
                    executor = RecordedTools(workspace, spec['scripts'], starting_seq=len(spec['actions']))
                    call = {'id': 'expected_changed_script_rejection', 'type': 'function',
                            'function': {'name': 'run_python', 'arguments': json.dumps({'path': 'prepare.py'})}}
                    try:
                        executor.execute(call)
                    except ValueError as error:
                        _require(str(error) == 'Only unchanged fixture scripts can execute in this pilot', 'Unexpected source-change error')
                        expected_error = {'type': type(error).__name__, 'message': str(error),
                                          'meaning': 'Declared executor coverage boundary; modified code was not executed'}
                    else:
                        raise AssertionError('Executor accepted changed fixture code')
                else:
                    _require(bundle['affected_ids'] == [], 'Unchanged fixture has an affected observation')
                    _require(bundle['changed_file_contents'] == [], 'Unchanged fixture has invented current content')
                _require(tree_hashes(workspace) == after_drift, 'Read-only checking or expected rejection changed the workspace')
                _require(hashlib.sha256(index.read_bytes()).hexdigest() == index_hash, 'Read-only checking changed the recorder index')
                _require(_code_hashes() == initial_code, 'Code changed during the offline experiment')
                row = {'case': active, 'scenario': scenario, 'condition': condition, 'passed': True,
                       'history_tool_calls': len(spec['actions']), 'history_messages': len(messages),
                       'goal_seed_ids': bundle['goal_seed_ids'], 'tail_seed_ids': bundle['tail_seed_ids'],
                       'changed_since_pause': bundle['changed_since_pause'],
                       'watch_changed_paths': bundle['watch_changed_paths'],
                       'goal_affected_ids': bundle['goal_affected_ids'],
                       'old_controls_detected': {p: bool(r['changed_paths']) for p, r in controls.items()},
                       'reusable_observations': bundle['reusable_observations'],
                       'renderings': rendered, 'capture_cost': checkpoint['capture_metadata'],
                       'check_cost': bundle['metadata'], 'independent_fact_audit_bytes': audit_bytes,
                       'expected_executor_error': expected_error,
                       'read_only_workspace_and_index': True, 'model_calls': 0, 'provider_tokens': 0}
                write_json(folder / 'evaluation.json', row)
                rows.append(row)
                write_json(root / 'cases.json', rows)
        results = {'cases': len(rows), 'passed': sum(row['passed'] for row in rows),
                   'workflows': len(scenarios.SCENARIOS), 'conditions_per_workflow': len(scenarios.CONDITIONS),
                   'model_calls': 0, 'provider_tokens': 0,
                   'main_changed': {'cases': 4, 'guard_detected': sum(bool(r['goal_affected_ids']) for r in rows if r['condition'] == 'main_changed'),
                                    'old_tail_detected': sum(r['old_controls_detected']['tail'] for r in rows if r['condition'] == 'main_changed'),
                                    'old_closure_detected': sum(r['old_controls_detected']['closure'] for r in rows if r['condition'] == 'main_changed')},
                   'capture_workspace_read_bytes': sum(r['capture_cost']['workspace_read_bytes'] for r in rows),
                   'check_workspace_read_bytes': sum(r['check_cost']['workspace_read_bytes'] for r in rows),
                   'capture_index_validation_bytes': sum(r['capture_cost']['index_validation_bytes'] for r in rows),
                   'check_index_validation_bytes': sum(r['check_cost']['index_validation_bytes'] for r in rows),
                   'limits': protocol['not_measured']}
        _require(len(rows) == protocol['cases'], 'Incomplete offline case matrix')
        write_json(root / 'results.json', results)
        write_json(root / 'audit.json', {'status': 'passed', 'cases': len(rows), 'model_calls': 0,
            'source_hashes_unchanged': _code_hashes() == initial_code,
            'case_workspace_and_index_unchanged_by_checks': all(r['read_only_workspace_and_index'] for r in rows),
            'independent_current_facts_and_visible_bodies_checked': True,
            'new_workflow_outputs_not_evaluated_as_resumed_model_success': True,
            'code_sha256': initial_code})
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return results
    except Exception as error:
        write_json(root / 'failure.json', {'case': active, 'completed_cases': len(rows),
            'error_type': type(error).__name__, 'error': str(error), 'model_calls': 0, 'provider_tokens': 0})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == '__main__':
    main()
