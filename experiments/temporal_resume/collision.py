"""Post-pilot distinguishability diagnostic, with no additional model calls.

Construct two real executed histories that converge to the same current files.
If a policy produces identical prompts for different required answers, its view
cannot identify the answer in both worlds. This is an information-loss witness,
not an empirical accuracy estimate or a pre-registered outcome of the pilot.
"""
import argparse
import copy
import hashlib
from pathlib import Path
import shutil
import sys

from experiments.script_resume import task, workflow
from experiments.temporal_resume import screen, audit


def alternate_history(folder, original):
    workspace = folder / 'after'
    task.copy_inputs(workspace)
    raw = (workspace / 'sales.csv').read_bytes()
    old_row, new_row = b'2026-01-03,notebook,2,12.50', b'2026-01-03,notebook,2,7.50'
    if raw.count(old_row) != 1:
        raise ValueError('controlled fixture row is not unique')
    (workspace / 'sales.csv').write_bytes(raw.replace(old_row, new_row))
    recorder = workflow.Recorder(workspace, task.SCRIPTS, original['history'][:2], sys.executable)
    for name in [*task.SCRIPTS, 'sales.csv']:
        recorder.read(name)
    recorder.run('clean_sales.py')
    recorder.read('cleaned.csv')
    recorder.run('summarize_sales.py')
    recorder.read('summary.json')
    recorder.read('report.html')
    historical = task.verify_artifacts(workspace, task.oracle(workspace))
    # Replay the same interleaved non-sales task observations through real reads.
    pending = {}
    for message in original['history'][len(recorder.history):]:
        if message.get('tool_calls'):
            for call in message['tool_calls']:
                pending[call['id']] = call['function']
        elif message['role'] == 'tool':
            call = pending.pop(message['tool_call_id'])
            if call['name'] != 'read_file':
                raise ValueError('unexpected operation in mixed-history template')
            name = workflow._strict_json(call['arguments'])['path']
            workflow.safe_path(workspace, name).write_text(message['content'])
            recorder.read(name)
        else:
            recorder.history.append(copy.deepcopy(message))
    if pending or len(recorder.history) != len(original['history']):
        raise ValueError('mixed-history template not fully replayed')
    checkpoint = recorder.seal(task.GOALS)
    shutil.copytree(workspace, folder / 'before')
    # Both possible histories converge to exactly the same current raw sales.
    (workspace / 'sales.csv').write_bytes(raw)
    task.mutate(workspace, 'valid_row_added')
    for name in ['study.json', 'inventory.json']:
        screen.put(workspace, name, original['current'][name])
    shutil.copytree(workspace, folder / 'drifted')
    evidence = workflow.repair(workspace, checkpoint, recorder.history)
    current = copy.deepcopy(original['current'])
    current['summary.json'] = task.verify_artifacts(workspace, task.oracle(workspace))
    references = copy.deepcopy(original['historical_reference'])
    for checkpoint_name in references:
        references[checkpoint_name]['summary.json'] = copy.deepcopy(historical)
    state = {**original, 'history': recorder.history, 'checkpoint': checkpoint,
             'evidence': evidence, 'current': current, 'historical_reference': references}
    for key, value in state.items():
        screen.save(folder / (key + '.json'), value)
    return state


def run(output, screening):
    output, screening = Path(output).resolve(), Path(screening).resolve()
    if output.exists():
        raise FileExistsError('collision output exists; no overwrite')
    audit.audit_screen(screening)
    original_folder = screening / 'workspaces/changed'
    original = {name: screen.load(original_folder / (name + '.json')) for name in
                ['history', 'checkpoint', 'anchors', 'evidence', 'current', 'direct_receipts', 'historical_reference']}
    output.mkdir(parents=True)
    alternate = alternate_history(output / 'world_b', original)
    b = screen.prepare_case(output / 'case_b', alternate, 'sales_comparison')
    source_case = screening / 'cases/changed__sales_comparison'
    expected_a, expected_b = screen.load(source_case / 'oracle.json'), screen.load(output / 'case_b/oracle.json')
    if expected_a == expected_b or original['current'] != alternate['current']:
        raise AssertionError('pair must differ in required answer and agree in current values')
    # Verify every current workspace file, not only model-visible aggregates.
    current_files = sorted(p.relative_to(original_folder / 'after').as_posix()
                           for p in (original_folder / 'after').rglob('*') if p.is_file())
    other_files = sorted(p.relative_to(output / 'world_b/after').as_posix()
                         for p in (output / 'world_b/after').rglob('*') if p.is_file())
    if current_files != other_files:
        raise AssertionError('current file inventories differ')
    for name in current_files:
        if (original_folder / 'after' / name).read_bytes() != (output / 'world_b/after' / name).read_bytes():
            raise AssertionError('current file bytes differ: ' + name)
    rows = {}
    for arm in screen.ARMS:
        a_messages = screen.load(source_case / (arm + '.json'))
        b_messages = screen.load(output / 'case_b' / (arm + '.json'))
        screen.save(output / 'case_a' / (arm + '.json'), a_messages)
        rows[arm] = {'same_model_input': a_messages == b_messages,
                     'a_sha256': workflow.digest(a_messages), 'b_sha256': workflow.digest(b_messages),
                     'a_bytes': len(workflow.canonical(a_messages)), 'b_bytes': len(workflow.canonical(b_messages))}
    for name in ['oracle.json', 'contract.json', 'metrics.json']:
        screen.save(output / 'case_a' / name, screen.load(source_case / name))
    if not rows['evidence_clear']['same_model_input'] or not rows['ordinary_clear']['same_model_input']:
        raise AssertionError('intended loss-of-history witness did not occur')
    if any(rows[arm]['same_model_input'] for arm in ['full', 'task_time_retrieval', 'field_retrieval', 'temporal_fields']):
        raise AssertionError('required historic distinction not retained')
    result = {'schema': 'temporal-collision/1', 'model_calls': 0, 'world_a_answer': expected_a,
              'world_b_answer': expected_b, 'identical_current_files': current_files, 'arms': rows,
              'world_b_temporal_coverage': b['arms']['temporal_fields'],
              'design': 'Post-pilot counterexample; not a pre-registered independent task or new model success/failure measurement.',
              'conclusion': 'Ordinary/evidence clearing map two different required historical answers to the same complete model request messages. A stateless responder receiving this identical input cannot reliably distinguish both worlds. Task/time retrieval also preserves the distinction; no unique advantage over that strong comparator.'}
    screen.save(output / 'summary.json', result)
    hashes = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(output.rglob('*')) if p.is_file()}
    screen.save(output / 'frozen.json', {'files_sha256': hashes,
         'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'source_screen_manifest_sha256': hashlib.sha256((screening / 'frozen.json').read_bytes()).hexdigest()})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--screen', required=True)
    args = parser.parse_args()
    print(workflow.canonical(run(args.output, args.screen)).decode())
