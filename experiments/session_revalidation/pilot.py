"""Controlled selection experiment; trajectories are authored, not LLM-generated."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments.session_revalidation.core import Recorder, revalidate


FLOWS = {
    'numeric_summary': {
        'raw': 'numbers.json', 'middle': 'sum.json', 'final': 'summary.json',
        'input': '[2, 5, 9]', 'new_input': '[2, 5, 90]',
        'first': "values = json.loads(Path('numbers.json').read_text())\nPath('sum.json').write_text(json.dumps(sum(values)))\n",
        'second': "total = json.loads(Path('sum.json').read_text())\nPath('summary.json').write_text(json.dumps({'total': total}))\n",
        'expected': '{"total": 16}',
    },
    'text_report': {
        'raw': 'notes.txt', 'middle': 'section.txt', 'final': 'report.md',
        'input': 'alpha beta', 'new_input': 'alpha gamma',
        'first': "text = Path('notes.txt').read_text()\nPath('section.txt').write_text(text.upper())\n",
        'second': "section = Path('section.txt').read_text()\nPath('report.md').write_text('# Report\\n' + section)\n",
        'expected': '# Report\nALPHA BETA',
    },
    'configuration_codegen': {
        'raw': 'settings.json', 'middle': 'constants.py', 'final': 'manifest.json',
        'input': '{"limit": 4}', 'new_input': '{"limit": 8}',
        'first': "settings = json.loads(Path('settings.json').read_text())\nPath('constants.py').write_text('LIMIT = ' + str(settings['limit']) + '\\n')\n",
        'second': "source = Path('constants.py').read_text()\nPath('manifest.json').write_text(json.dumps({'source': source}))\n",
        'expected': '{"source": "LIMIT = 4\\n"}',
    },
}
MUTATIONS = ('unchanged', 'recent_output', 'old_input', 'old_script',
             'missing_input', 'unrelated_old', 'unrelated_recent')
WINDOWS = (8, 16, 32)
POLICIES = ('all', 'tail', 'closure')


def dump(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_existing(repo):
    rows = []
    for path in sorted((repo / 'runs').rglob('checkpoint.json')):
        state = json.loads(path.read_text())
        messages = state['messages']
        calls, returns = [], []
        for msg in messages:
            calls.extend(call['id'] for call in msg.get('tool_calls') or [])
            if msg['role'] == 'tool':
                returns.append(msg['tool_call_id'])
        rows.append({'path': str(path.relative_to(repo)), 'sha256': digest(path),
                     'status': state['status'], 'messages': len(messages),
                     'calls': len(calls), 'results': len(returns),
                     'ids_paired': Counter(calls) == Counter(returns)})
    paused = [r for r in rows if r['status'] == 'paused']
    return {'scope': 'runs/**/checkpoint.json; not every trajectory format',
            'count': len(rows), 'max_calls': max(r['calls'] for r in rows),
            'paused_count': len(paused), 'paused_max_calls': max(r['calls'] for r in paused),
            'over_32': sum(r['calls'] > 32 for r in rows), 'records': rows}


def build_case(directory, flow, distractions):
    directory.mkdir(parents=True)
    workspace = directory / 'workspace'
    workspace.mkdir()
    (workspace / flow['raw']).write_text(flow['input'])
    for name, body in [('stage_a.py', flow['first']), ('stage_b.py', flow['second'])]:
        (workspace / name).write_text('from pathlib import Path\nimport json\n' + body)
    for i in range(distractions):
        (workspace / f'unrelated_{i:03d}.txt').write_text(f'Independent note {i}.\n' * 50)
    index = directory / 'observations.sqlite3'
    started = time.perf_counter()
    recorder = Recorder(workspace, index)
    trace = []
    try:
        for script in ('stage_a.py', 'stage_b.py'):
            prepared = recorder.prepare_python(script)
            subprocess.run([sys.executable, '-I', '-B', script], cwd=workspace,
                           env={'PATH': os.defpath, 'PYTHONIOENCODING': 'utf-8'},
                           check=True, capture_output=True, timeout=10)
            seq = recorder.finish_python(prepared)
            trace.append({'seq': seq, 'tool': 'run_python', 'path': script})
        if (workspace / flow['final']).read_text() != flow['expected']:
            raise AssertionError('Independent baseline answer check failed')
        for i in range(distractions):
            name = f'unrelated_{i:03d}.txt'
            seq = recorder.read(name)
            trace.append({'seq': seq, 'tool': 'read_file', 'path': name})
        seq = recorder.read(flow['final'])
        trace.append({'seq': seq, 'tool': 'read_file', 'path': flow['final']})
        capture_bytes = recorder.capture_bytes
    finally:
        recorder.close()
    dump(directory / 'authored_trace.json', trace)
    return {'workspace': workspace, 'index': index, 'events': len(trace),
            'final_seq': seq, 'recording_bytes': capture_bytes,
            'recording_elapsed_ms_including_script_execution': round((time.perf_counter() - started)*1000, 3),
            'index_bytes': index.stat().st_size}


def mutate(workspace, flow, name, distractions):
    # Only freshly created experiment copies are mutated. This is eval-side truth.
    targets = {'recent_output': flow['final'], 'old_input': flow['raw'],
               'old_script': 'stage_a.py', 'missing_input': flow['raw'],
               'unrelated_old': 'unrelated_000.txt',
               'unrelated_recent': f'unrelated_{distractions - 1:03d}.txt'}
    if name == 'unchanged':
        return []
    path = workspace / targets[name]
    if name == 'missing_input':
        path.rename(workspace / 'removed_input_for_evaluation')
    elif name == 'old_input':
        path.write_text(flow['new_input'])
    elif name == 'old_script':
        # Change semantics of the first stage while keeping old output bytes.
        path.write_text(path.read_text().replace(flow['first'],
                        flow['first'] + "Path('" + flow['middle'] + "').write_text('changed')\n"))
    else:
        path.write_text(path.read_text() + '\nChanged during pause.\n')
    return [targets[name]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    dump(out / 'history_audit.json', audit_existing(repo))
    results, recordings = [], []
    for flow_name, flow in FLOWS.items():
        for distractions in (3, 13, 45):
            case = out / f'{flow_name}_{distractions + 3}'
            base = build_case(case / 'baseline', flow, distractions)
            recordings.append({k: v for k, v in base.items() if k not in {'workspace', 'index'}} |
                              {'flow': flow_name})
            index_before = digest(base['index'])
            for mutation in MUTATIONS:
                workspace = case / mutation
                shutil.copytree(base['workspace'], workspace)
                truth = mutate(workspace, flow, mutation, distractions)
                relevant = [] if mutation.startswith('unrelated') else truth
                files_before = {str(p.relative_to(workspace)): digest(p) for p in workspace.iterdir()}
                for window in WINDOWS:
                    for policy in POLICIES:
                        report = revalidate(workspace, base['index'], policy, window)
                        found = set(report['changed_paths'])
                        report.update(flow=flow_name, mutation=mutation,
                                      truth_changed_paths=truth, truth_relevant_paths=relevant,
                                      missed_relevant_paths=sorted(set(relevant) - found),
                                      unrelated_changed_alerts=sorted(found - set(relevant)),
                                      nonexistent_change_alerts=sorted(found - set(truth)),
                                      final_observation_flagged=base['final_seq'] in report['affected_ids'])
                        if policy in ('all', 'closure') and set(relevant) - found:
                            raise AssertionError('Relevant mutation missed in controlled graph')
                        if found - set(truth):
                            raise AssertionError('Claimed a file changed when it did not')
                        if relevant and policy in ('all', 'closure') and not report['final_observation_flagged']:
                            raise AssertionError('Failed to propagate invalidation to final observation')
                        results.append(report)
                if files_before != {str(p.relative_to(workspace)): digest(p) for p in workspace.iterdir()}:
                    raise AssertionError('Detector modified experiment workspace')
            if digest(base['index']) != index_before:
                raise AssertionError('Detector modified evidence index')
    dump(out / 'recording_costs.json', recordings)
    dump(out / 'results.json', results)
    summary = []
    for window in WINDOWS:
        for policy in POLICIES:
            rows = [r for r in results if r['window'] == window and r['policy'] == policy and r['total_events'] == 48]
            summary.append({'history_events': 48, 'window': window, 'policy': policy, 'rows': len(rows),
                            'relevant_cases': sum(bool(r['truth_relevant_paths']) for r in rows),
                            'detected_relevant_cases': sum(bool(r['truth_relevant_paths']) and not r['missed_relevant_paths'] for r in rows),
                            'cases_with_unrelated_alerts': sum(bool(r['unrelated_changed_alerts']) for r in rows),
                            'mean_checked_files': sum(r['checked_files'] for r in rows)/len(rows),
                            'mean_read_bytes': sum(r['read_bytes'] for r in rows)/len(rows)})
    dump(out / 'summary.json', {'source': 'authored controlled traces, not natural agent sessions',
                               'evaluations': len(results), 'model_calls': 0,
                               'llm_token_savings_measured': False, 'long_history': summary})
    print(json.dumps({'output': str(out), 'evaluations': len(results), 'long_history': summary}, indent=2))


if __name__ == '__main__':
    main()
