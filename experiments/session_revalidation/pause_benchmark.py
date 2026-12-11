"""Offline explicit-goal and pause-baseline experiments; no model requests.

Controlled task traces are inherited fixtures, not independent real-world tasks.
Goal paths are declared before mutations; only the evaluator uses relevance labels.
"""
import argparse
import json
from pathlib import Path
import shutil

from experiments.session_revalidation import core
from experiments.session_revalidation.budget_selection import plan, check_plan
from experiments.session_revalidation.pause_checkpoint import capture_pause, check_pause
from experiments.session_revalidation.layout_benchmark import (
    LAYOUTS, RELEVANT_PATHS, IRRELEVANT_PATHS, build_layout, hashes,
    independent_live_target, mutate_path,
)
from experiments.session_revalidation.boundary_audit import run as build_boundary
from experiments.session_revalidation.live_pilot import hash_bytes, write_json


POLICIES = ('all', 'closure', 'goal_file_only', 'goal_closure', 'goal_tail_closure')
FILE_BUDGETS = (37, 50)
GOALS = ['main_draft.json']
WINDOW = 8


def prepare(workspace, index, policy, budget):
    if policy == 'goal_file_only':
        facts, size = core.snapshots(workspace, GOALS)
        return {'policy': policy, 'paths': GOALS, 'pause_facts': facts,
                'pause_read_bytes': size, 'file_budget': budget}
    if policy in ('all', 'closure'):
        return plan(index, policy, budget, WINDOW)
    return capture_pause(workspace, index, GOALS, budget, WINDOW,
                         include_recent=policy == 'goal_tail_closure')


def check(workspace, index, policy, saved, goal_seq):
    if policy == 'goal_file_only':
        facts, size = core.snapshots(workspace, saved['paths'])
        changed = sorted(p for p in facts if facts[p] != saved['pause_facts'][p])
        return {'selected_paths': saved['paths'], 'checked_files': len(facts),
                'read_bytes': size, 'changed_paths': changed,
                'affected_ids': [goal_seq] if changed else [],
                'goal_requires_review': bool(changed), 'model_calls': 0}
    if policy in ('all', 'closure'):
        result = check_plan(workspace, index, saved)
    else:
        result = check_pause(workspace, index, saved)
        result['changed_paths'] = result['changed_since_pause']
    result['goal_requires_review'] = goal_seq in result['affected_ids']
    return result


def layouts(root):
    rows, fixtures = [], {}
    for layout in LAYOUTS:
        folder = root / layout
        folder.mkdir()
        workspace, index = folder / 'workspace', folder / 'observations.sqlite3'
        fixture = build_layout(workspace, index, layout)
        write_json(folder / 'fixture.json', fixture)
        fixtures[layout] = {k: fixture[k] for k in ('event_count', 'recording_bytes', 'index_bytes')}
        goal_seq, = [event['seq'] for event in fixture['events'] if event['path'] == '90_draft.py']
        before, frozen = hashes(workspace), hash_bytes(index.read_bytes())
        wanted = independent_live_target(workspace)
        arms = []
        for budget in FILE_BUDGETS:
            for policy in POLICIES:
                row = {'layout': layout, 'policy': policy, 'file_budget': budget,
                       'declared_goal_paths': GOALS, 'goal_producer_seq': goal_seq}
                try:
                    saved = prepare(workspace, index, policy, budget)
                except ValueError as error:
                    if str(error) != 'File budget exceeded; selection is not truncated':
                        raise
                    row.update(feasible=False, error=str(error), current_files_read=0)
                else:
                    unchanged = check(workspace, index, policy, saved, goal_seq)
                    assert unchanged['changed_paths'] == []
                    assert not unchanged['goal_requires_review']
                    row.update(feasible=True, unchanged_check=unchanged,
                               checked_files=unchanged['checked_files'],
                               selected_paths=unchanged['selected_paths'],
                               relevant_detected=0, irrelevant_notices=0,
                               relevant_goal_review=0, irrelevant_goal_review=0,
                               mutation_checks=[], checkpoint_bytes=None,
                               pause_capture_read_bytes=None)
                    if policy in ('goal_closure', 'goal_tail_closure'):
                        row['checkpoint_bytes'] = len((json.dumps(saved, ensure_ascii=False, indent=2) + '\n').encode())
                        # Measured current bytes at pause, distinct from index metadata.
                        row['pause_capture_read_bytes'] = sum(f.get('bytes', 0) for f in saved['pause_facts'].values())
                    elif policy == 'goal_file_only':
                        row['pause_capture_read_bytes'] = saved['pause_read_bytes']
                    write_json(folder / f'{policy}__k{budget}.json', saved)
                    arms.append((row, saved))
                rows.append(row)
        assert hashes(workspace) == before and hash_bytes(index.read_bytes()) == frozen
        manifest = []
        for changed_path in RELEVANT_PATHS + IRRELEVANT_PATHS:
            target = folder / 'mutations' / changed_path.replace('.', '_')
            shutil.copytree(workspace, target)
            mutate_path(target, changed_path)
            changed = hashes(target)
            relevant = changed_path in RELEVANT_PATHS
            assert sorted(p for p in changed if changed[p] != before[p]) == [changed_path]
            assert (independent_live_target(target) != wanted) == relevant
            manifest.append({'path': changed_path, 'relevant': relevant,
                             'workspace_sha256': changed, 'independent_target_changed': relevant})
            for row, saved in arms:
                result = check(target, index, row['policy'], saved, goal_seq)
                detected = changed_path in result['changed_paths']
                assert result['changed_paths'] == ([changed_path] if changed_path in row['selected_paths'] else [])
                row['mutation_checks'].append({'path': changed_path, 'relevant': relevant,
                                               'detected': detected, 'check': result})
                row['relevant_detected' if relevant else 'irrelevant_notices'] += int(detected)
                row['relevant_goal_review' if relevant else 'irrelevant_goal_review'] += int(result['goal_requires_review'])
            assert hashes(target) == changed and hash_bytes(index.read_bytes()) == frozen
        write_json(folder / 'mutation_manifest.json', manifest)
        write_json(root / 'layout_results.json', rows)
        print(json.dumps({'layout': layout, 'cells_complete': len(rows)}, ensure_ascii=False), flush=True)
    return rows, fixtures


def temporal(root):
    preparation = root / 'preparation'
    build_boundary(preparation)
    workspace, index = preparation / 'seed' / 'workspace', preparation / 'seed' / 'observations.sqlite3'
    paused, frozen = hashes(workspace), hash_bytes(index.read_bytes())
    checkpoints = {policy: capture_pause(workspace, index, ['result.json'], 3, 4,
                                         include_recent=policy == 'goal_tail_closure')
                   for policy in ('goal_closure', 'goal_tail_closure')}
    for policy, checkpoint in checkpoints.items():
        write_json(root / f'{policy}.json', checkpoint)
    rows = []
    conditions = ('unchanged', 'parameter_to_3', 'parameter_back_to_1', 'parameter_deleted', 'unobserved_file_added')
    for condition in conditions:
        target = root / condition / 'workspace'
        shutil.copytree(workspace, target)
        if condition in ('parameter_to_3', 'parameter_back_to_1'):
            (target / 'parameter.json').write_text(json.dumps({'scale': 3 if condition == 'parameter_to_3' else 1}))
        elif condition == 'parameter_deleted':
            # Delete only this fresh experiment's isolated copy, never user files.
            (target / 'parameter.json').unlink()
        elif condition == 'unobserved_file_added':
            (target / 'new_unobserved.txt').write_text('outside the declared recorded scope')
        before = hashes(target)
        actual = sorted(p for p in paused.keys() | before.keys() if paused.get(p) != before.get(p))
        checks = {policy: check_pause(target, index, checkpoint) for policy, checkpoint in checkpoints.items()}
        expected = [] if condition in ('unchanged', 'unobserved_file_added') else ['parameter.json']
        for policy, result in checks.items():
            assert result['changed_since_pause'] == expected
            assert result['goal_affected_ids'] == ([3] if expected else [])
            if policy == 'goal_tail_closure':
                assert result['stale_at_pause_ids'] == [1, 2]
            else:
                assert result['stale_at_pause_ids'] == []
        assert hashes(target) == before and hash_bytes(index.read_bytes()) == frozen
        rows.append({'condition': condition, 'actual_changed_paths': actual,
                     'pause_workspace_sha256': paused, 'resume_workspace_sha256': before,
                     'checks': checks})
    write_json(root / 'results.json', rows)
    return rows


def run(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).parent
    write_json(root / 'protocol.json', {
        'model_calls': 0, 'trajectory': 'controlled scripted traces; not model-generated dialogs',
        'goal_declaration': 'main_draft.json is an explicit existing dependency of pending publication, declared before any mutation',
        'layouts': LAYOUTS, 'policies': POLICIES, 'file_budgets': FILE_BUDGETS,
        'window': WINDOW, 'goal_paths': GOALS, 'relevant_paths': RELEVANT_PATHS,
        'irrelevant_paths': IRRELEVANT_PATHS,
        'budget_unit': 'unique paths, not equal bytes or metadata cost',
        'failure_policy': 'budget infeasibility recorded; all unexpected errors halt; no fallback or retry',
        'temporal_conditions': ['unchanged', 'parameter_to_3', 'parameter_back_to_1', 'parameter_deleted', 'unobserved_file_added'],
        'limitations': ['explicit goal information is additional input versus recency baselines',
                        'event-level dependencies are conservative, not semantic necessity',
                        'pause differences are net bytes in tracked scope, not a history of all environmental changes',
                        'no automatic natural-language goal discovery, no model token savings measured'],
        'code_sha256': {name: hash_bytes((code / name).read_bytes()) for name in
                        ('pause_benchmark.py', 'pause_checkpoint.py', 'layout_benchmark.py',
                         'boundary_audit.py', 'budget_selection.py', 'core.py', 'branched_task.py', 'live_pilot.py')},
    })
    try:
        rows, fixtures = layouts(root)
        temporal_rows = temporal(root / 'temporal')
        summary = {'status': 'completed', 'model_calls': 0, 'scope_cells': len(rows),
                   'feasible_cells': sum(r['feasible'] for r in rows),
                   'infeasible_cells': sum(not r['feasible'] for r in rows),
                   'mutation_checks': sum(len(r.get('mutation_checks', [])) for r in rows),
                   'unchanged_checks': sum(r['feasible'] for r in rows),
                   'temporal_checks': sum(len(r['checks']) for r in temporal_rows),
                   'fixtures': fixtures, 'checks_read_only_verified': True}
        write_json(root / 'completion.json', summary)
        return summary
    except Exception as error:
        write_json(root / 'failure.json', {'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False, indent=2))
