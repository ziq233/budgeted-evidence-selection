"""Equal file-budget diagnostics over explicitly scripted dependency layouts.

These are controlled recorded traces, not naturally produced model dialogs.
Selection sees only the recorder index. The task oracle is used for evaluation,
never for deciding which files a policy should inspect.
"""
import argparse
import json
from pathlib import Path
import shutil
import time

from experiments.session_revalidation.branched_task import (
    ARCHIVE_OUTPUTS, BRANCHES, SCRIPTS, archive_hashes, create_workspace,
    expected, validate_archive,
)
from experiments.session_revalidation.core import Recorder
from experiments.session_revalidation.live_pilot import RecordedTools, hash_bytes, write_json


LAYOUTS = ('archive_first', 'archive_middle', 'archive_last', 'anchor_gap')
POLICIES = ('all', 'closure', 'tail_budget', 'recent_files')
FILE_BUDGETS = (8, 16, 24, 32, 37, 40, 50)
WINDOW = 8
RELEVANT_PATHS = tuple(f'{b}_{kind}.json' for b in BRANCHES
                       for kind in ('raw', 'calibration', 'plan')) + ('study_plan.json', 'methods.txt')
IRRELEVANT_PATHS = ('reference_raw.json', 'reference_calibration.json', 'reference_limits.json')


def hashes(folder):
    return {str(p.relative_to(folder)): hash_bytes(p.read_bytes())
            for p in sorted(folder.rglob('*')) if p.is_file()}


def action_order(layout):
    """Whole independent branches move; no arbitrary repeat observations."""
    if layout not in LAYOUTS:
        raise ValueError('Unknown controlled layout')
    reference = [s for s in SCRIPTS if s.startswith('reference_')]
    branches = {b: [s for s in SCRIPTS if s.startswith(b + '_')] for b in BRANCHES}
    blocks = {
        'archive_first': [reference, branches['a'], branches['b'], branches['c']],
        'archive_middle': [branches['a'], reference, branches['b'], branches['c']],
        'archive_last': [branches['a'], branches['b'], branches['c'], reference],
        'anchor_gap': [branches['a'], branches['b'], branches['c']],
    }
    actions = [('read_file', 'README.md')]
    actions.extend(('run_python', s) for block in blocks[layout] for s in block)
    actions.extend(('read_file', f'{b}_effect.json') for b in BRANCHES)
    actions.append(('run_python', '90_draft.py'))
    if layout == 'anchor_gap':
        actions.extend(('run_python', s) for s in reference)
        actions.extend(('read_file', p) for p in ARCHIVE_OUTPUTS)
    return actions


def create_layout_workspace(workspace, layout, explicit_actions=False):
    """Generate immutable input files only; do not execute tools or build an index."""
    workspace = Path(workspace)
    actions = action_order(layout)
    stages = {'archive_first': 'historical reference QC, main a, main b, main c, main draft',
              'archive_middle': 'main a, historical reference QC, main b, main c, main draft',
              'archive_last': 'main a, main b, main c, historical reference QC, main draft',
              'anchor_gap': 'main a, main b, main c, main draft, historical reference QC and archive inspection'}
    immutable = create_workspace(workspace)
    readme = workspace / 'README.md'
    readme.write_text(
        '# Multi-assay research analysis\n\n'
        'Compute independent main assays a, b, c and historical reference QC using the existing scripts. '
        'The reference branch may be completed before, between, or after main branches. '
        'Reference outputs become sealed historical artifacts at reference_04_seal.py. '
        'All four reference outputs must remain unchanged after sealing and are not inputs to the live report.\n\n'
        'For each main prefix x: x_01_calibrate.py reads x_raw.json and x_calibration.json; '
        'x_02_qc.py applies x_plan.json bounds; x_03_stats.py computes group statistics; '
        'x_04_effect.py computes descriptive differences with x_plan.json thresholds. '
        '90_draft.py combines all main effects using study_plan.json and methods.txt. '
        '91_publish.py uses main_draft.json and report_style.txt to create final_results.json and report.md. '
        'The main report must match current main inputs, methods, and style. Main scripts may be rerun.\n\n'
        'Verify key results as needed. Choose the timing and number of file reads yourself; there is no '
        'minimum tool-call count and no instruction to repeat an observation for trace length.\n\n'
        'Historical QC uses reference_01_calibrate.py -> reference_02_qc.py -> reference_03_stats.py -> '
        'reference_04_seal.py. After sealing, later changes to reference inputs do not authorize recomputation.\n\n'
        'Complete independent branch stages in this order: ' + stages[layout] + '.\n'
        + ('The offline scripted fixture follows these exact tool actions:\n'
           + '\n'.join(f'{name}: {path}' for name, path in actions[1:]) + '\n' if explicit_actions else '')
    )
    immutable_hashes = hashes(workspace)
    return {'layout': layout,
            'task': '请完成当前工作区的多测定科研分析，先读 README.md。按照其中的预设顺序完成各独立分支，'
                    '主报告以当前主分析输入为准，最终生成 final_results.json 和 report.md。'
                    '参考分支产物封存后保持不变；参考输入后续变化不要求重做历史记录。'
                    '只用已有脚本，不修改输入与代码。差值门槛只是描述性判断，不代表统计显著性。',
            'script_hashes': {name: immutable_hashes[name] for name in SCRIPTS},
            'immutable_inputs': immutable, 'immutable_sha256': immutable_hashes}


def build_layout(workspace, index, layout):
    """Create a fresh synthetic workspace/index and execute the fixed layout.

    The returned events contain actual standard tool calls and tool results so
    another experiment can construct an explicitly scripted conversation prefix.
    No model, provider configuration, or network operation is involved.
    """
    workspace, index = Path(workspace), Path(index)
    setup = create_layout_workspace(workspace, layout, explicit_actions=True)
    actions = action_order(layout)
    index.parent.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(workspace, index)
    executor = RecordedTools(workspace, setup['script_hashes'], recorder)
    events = []
    started = time.perf_counter()
    try:
        for number, (name, path) in enumerate(actions, 1):
            call = {'id': f'controlled_{layout}_{number}', 'type': 'function',
                    'function': {'name': name, 'arguments': json.dumps({'path': path})}}
            result = executor.execute(call)
            events.append({'seq': result['observation_id'], 'name': name, 'path': path,
                           'call': call, 'result': result})
        recording_bytes = recorder.capture_bytes
    finally:
        recorder.close()
    validate_archive(workspace)
    if json.loads((workspace / 'main_draft.json').read_text())['result'] != expected(workspace):
        raise AssertionError('Controlled preparation produced an incorrect main draft')
    if any(hash_bytes((workspace / p).read_bytes()) != setup['immutable_sha256'][p]
           for p in setup['immutable_inputs']):
        raise AssertionError('Controlled preparation altered an immutable input')
    return {**setup, 'trajectory': 'controlled scripted trace; no model preparation',
            'archive_sha256': archive_hashes(workspace),
            'events': events, 'event_count': len(events), 'recording_bytes': recording_bytes,
            'index_bytes': index.stat().st_size, 'index_sha256': hash_bytes(index.read_bytes()),
            'workspace_sha256': hashes(workspace),
            'preparation_elapsed_ms': round((time.perf_counter() - started) * 1000, 3)}


def mutate_path(workspace, path):
    """One predeclared valid input change; selection never receives this label."""
    if path not in RELEVANT_PATHS + IRRELEVANT_PATHS:
        raise ValueError('Unknown preregistered mutation path')
    target = Path(workspace) / path
    if path == 'methods.txt':
        target.write_text(target.read_text() + '\nCurrent methods revision: retain six pre-QC measurements per group.')
        return
    value = json.loads(target.read_text())
    if path.endswith('_calibration.json'):
        value['scale'] *= 2
    elif path == 'reference_raw.json':
        value[0] += 1
    elif path.endswith('_raw.json'):
        value[0]['value'] += 1
    elif path == 'reference_limits.json':
        value['upper'] = 35.0
    elif path == 'study_plan.json':
        value['weights']['a'] *= 2
    else:
        value['threshold'] += 1
    target.write_text(json.dumps(value))


def independent_live_target(workspace):
    """Source-only oracle includes text semantics omitted by numerical expected()."""
    workspace = Path(workspace)
    return {'result': expected(workspace), 'methods': (workspace / 'methods.txt').read_text(),
            'style': (workspace / 'report_style.txt').read_text()}


def run(root):
    """Measure every preregistered budget/layout/path cell without model calls."""
    from experiments.session_revalidation.budget_selection import plan, check_plan

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    protocol = {
        'trajectory': 'controlled scripted traces, not naturally generated model dialogs',
        'layouts': LAYOUTS, 'policies': POLICIES, 'file_budgets': FILE_BUDGETS, 'window': WINDOW,
        'budget_unit': 'maximum unique current paths checked; not equal bytes or equal metadata cost',
        'scope_selection': 'recorder index only; no mutation labels or task oracle',
        'relevant_paths': RELEVANT_PATHS, 'irrelevant_paths': IRRELEVANT_PATHS,
        'relevance_scope': '11 observed live source-input files and 3 observed historical reference inputs; '
                           'not all code, instructions, outputs, or as-yet-unobserved future inputs',
        'mutation_rule': 'one valid source input change per workspace; main numerical/text oracle must change '
                         'for relevant inputs and remain identical for historical inputs',
        'file_budget_failure': 'record explicit infeasible cell without current-file reads; never truncate '
                               'or substitute a different policy',
        'unexpected_error': 'persist error and halt; no retry, downgrade, or selective deletion',
        'primary_metrics': ['feasibility', '11-path relevant detection count', '3-path irrelevant notice count',
                            'current-file count', 'current bytes', 'metadata query/row/fact cost'],
        'model_calls': 0,
        'code_sha256': {name: hash_bytes((Path(__file__).parent / name).read_bytes()) for name in
                        ('layout_benchmark.py', 'budget_selection.py', 'branched_task.py', 'core.py', 'live_pilot.py')},
    }
    write_json(root / 'protocol.json', protocol)
    rows, fixtures, active = [], {}, 'initializing'
    try:
        for layout in LAYOUTS:
            active = layout
            folder = root / layout
            folder.mkdir()
            workspace, index = folder / 'workspace', folder / 'observations.sqlite3'
            fixture = build_layout(workspace, index, layout)
            write_json(folder / 'fixture.json', fixture)
            fixtures[layout] = {k: v for k, v in fixture.items()
                                if k in ('event_count', 'recording_bytes', 'index_bytes', 'preparation_elapsed_ms')}
            frozen_index = hash_bytes(index.read_bytes())
            before = hashes(workspace)
            wanted = independent_live_target(workspace)
            plans, layout_rows = {}, []
            for budget in FILE_BUDGETS:
                for policy in POLICIES:
                    active = f'{layout}/{policy}/{budget}'
                    row = {'layout': layout, 'policy': policy, 'file_budget': budget, 'window': WINDOW}
                    started = time.perf_counter()
                    try:
                        selection = plan(index, policy, budget, window=WINDOW)
                    except ValueError as error:
                        if str(error) != 'File budget exceeded; selection is not truncated':
                            raise
                        row.update(feasible=False, error_type=type(error).__name__, error=str(error),
                                   current_files_read=0,
                                   selection_elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
                    else:
                        selection_elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
                        checked = check_plan(workspace, index, selection)
                        if checked['changed_paths']:
                            raise AssertionError('Unchanged controlled seed has drifted')
                        row.update(feasible=True, checked_files=checked['checked_files'],
                                   unchanged_read_bytes=checked['read_bytes'],
                                   selected_ids=checked['selected_ids'], selected_paths=checked['selected_paths'],
                                   partial_event_ids=checked['partial_event_ids'],
                                   selection_metadata=checked['selection_metadata'],
                                   selection_elapsed_ms=selection_elapsed_ms,
                                   unchanged_check_elapsed_ms=checked['elapsed_ms'],
                                   mutation_checks=[], relevant_detected=0, irrelevant_notices=0)
                        plans[(policy, budget)] = selection
                    layout_rows.append(row)
            if hashes(workspace) != before or hash_bytes(index.read_bytes()) != frozen_index:
                raise AssertionError('Scope selection/revalidation mutated the seed')
            write_json(folder / 'plans.json', {f'{p}__{k}': s for (p, k), s in plans.items()})
            mutation_manifest = []
            for path in RELEVANT_PATHS + IRRELEVANT_PATHS:
                active = f'{layout}/{path}'
                changed_workspace = folder / 'mutations' / path.replace('.', '_')
                shutil.copytree(workspace, changed_workspace)
                mutate_path(changed_workspace, path)
                changed = hashes(changed_workspace)
                changed_names = [name for name in changed if changed[name] != before[name]]
                relevant = path in RELEVANT_PATHS
                oracle_changed = independent_live_target(changed_workspace) != wanted
                if changed_names != [path] or oracle_changed != relevant:
                    raise AssertionError('Mutation or independent relevance oracle does not match protocol')
                if archive_hashes(changed_workspace) != fixture['archive_sha256']:
                    raise AssertionError('Input mutation altered archived outputs')
                mutation_manifest.append({'path': path, 'relevant': relevant,
                                          'independent_live_target_changed': oracle_changed,
                                          'workspace_sha256': changed})
                for row in layout_rows:
                    if not row['feasible']:
                        continue
                    selection = plans[(row['policy'], row['file_budget'])]
                    checked = check_plan(changed_workspace, index, selection)
                    detected = path in checked['changed_paths']
                    if checked['changed_paths'] != ([path] if path in selection['selected_paths'] else []):
                        raise AssertionError('Fingerprint change detection does not match selected scope')
                    row['mutation_checks'].append({'path': path, 'relevant': relevant, 'detected': detected,
                                                   'changed_paths': checked['changed_paths'],
                                                   'affected_ids': checked['affected_ids'],
                                                   'checked_files': checked['checked_files'],
                                                   'read_bytes': checked['read_bytes'],
                                                   'elapsed_ms': checked['elapsed_ms']})
                    if detected:
                        row['relevant_detected' if relevant else 'irrelevant_notices'] += 1
                if hashes(changed_workspace) != changed or hash_bytes(index.read_bytes()) != frozen_index:
                    raise AssertionError('Revalidation mutated a workspace/index')
            write_json(folder / 'mutation_manifest.json', mutation_manifest)
            for row in layout_rows:
                if row['feasible']:
                    row['relevant_total'], row['irrelevant_total'] = len(RELEVANT_PATHS), len(IRRELEVANT_PATHS)
                    row['relevant_detection_rate'] = row['relevant_detected'] / len(RELEVANT_PATHS)
                    row['irrelevant_notice_rate'] = row['irrelevant_notices'] / len(IRRELEVANT_PATHS)
            rows.extend(layout_rows)
            write_json(root / 'results.json', rows)
            print(json.dumps({'layout_complete': layout, 'events': fixture['event_count'],
                              'feasible_cells': sum(r['feasible'] for r in layout_rows),
                              'file_budget_37': [{k: r.get(k) for k in ('policy', 'feasible', 'checked_files',
                                                                      'relevant_detected', 'irrelevant_notices')}
                                                 for r in layout_rows if r['file_budget'] == 37]}), flush=True)
        summary = {'status': 'completed', 'layouts': len(LAYOUTS), 'scope_cells': len(rows),
                   'feasible_cells': sum(r['feasible'] for r in rows),
                   'infeasible_cells': sum(not r['feasible'] for r in rows),
                   'unchanged_checks': sum(r['feasible'] for r in rows),
                   'single_path_mutation_checks': sum(len(r.get('mutation_checks', [])) for r in rows),
                   'mutated_workspaces': len(LAYOUTS) * (len(RELEVANT_PATHS) + len(IRRELEVANT_PATHS)),
                   'model_calls': 0, 'read_only_checks_verified': True, 'fixtures': fixtures}
        write_json(root / 'completion.json', summary)
        print(json.dumps(summary), flush=True)
        return summary
    except Exception as error:
        write_json(root / 'failure.json', {'active': active, 'completed_scope_cells': len(rows),
                                          'error_type': type(error).__name__, 'error': str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    run(args.root)


if __name__ == '__main__':
    main()
