"""Mixed-history, multiple-checkpoint falsification screen; zero model calls."""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal
import hashlib
from pathlib import Path
import shutil
import time

from experiments.concord_migration.transport import canonical, _strict_json
from experiments.script_resume import task, workflow
from experiments.temporal_resume import selector

ARMS = ['full', 'ordinary_clear', 'evidence_clear', 'task_time_retrieval',
        'field_retrieval', 'temporal_fields']
CONDITIONS = ['unchanged', 'changed', 'irrelevant_change']
QUERIES = ['sales_current', 'sales_comparison', 'study_departure', 'study_first',
           'inventory_comparison', 'two_task_comparison']
MAX_VIEW_BYTES = 64_000


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(canonical(value) + b'\n')


def load(path):
    return _strict_json(Path(path).read_text())


def put(workspace, name, value):
    # Only controlled synthetic fixtures in a newly created run workspace.
    (workspace / name).write_bytes(canonical(value) + b'\n')


def capture(folder, condition):
    if condition not in CONDITIONS:
        raise ValueError('unknown drift condition')
    workspace = folder / 'after'
    recorder, _ = task.capture(workspace)
    recorder.history.append({'role': 'user', 'content':
        '另一个任务：记录模型评测 study.json。延迟上限固定为 150 ms，后续仍按这个上限判断。'
        'inventory.json 是另一个库存任务。它们与销售无关，均为本实验合成数据。'})
    first = {
        'study.json': {'model': 'synthetic-alpha', 'latency_ms': 120, 'quality': 82,
                       'samples': 60, 'dataset': 'synthetic-validation', 'comment': 'first experiment'},
        'inventory.json': {'item': 'sample-kit', 'units': 8, 'location': 'lab-a',
                          'reserved': 2, 'comment': 'synthetic inventory'},
    }
    for name, value in first.items():
        put(workspace, name, value)
        recorder.read(name)
    anchors = {}

    def anchor(name):
        recorder.history.append({'role': 'user', 'content': '[checkpoint:' + name + ']'})
        anchors[name] = len(recorder.history) - 1

    anchor('first')
    departed = copy.deepcopy(first)
    departed['study.json'].update(latency_ms=140, quality=88, samples=90, comment='second experiment')
    departed['inventory.json'].update(units=11, reserved=3)
    recorder.history.append({'role': 'user', 'content': '离开会话前再读取一次评测与库存，以此作为 departure 基准。'})
    for name, value in departed.items():
        put(workspace, name, value)
        recorder.read(name)
    recorder.history.append({'role': 'assistant', 'content':
        '当前评测满足约定的延迟上限；销售合计也未超过 170.00。以上是离开前的判断。'})
    recorder.history.append({'role': 'user', 'content': '顺便记录另两个无关事项：reading.json 和 meeting.json。'})
    unrelated = {
        'reading.json': {'papers': ['Build Systems a la Carte', 'Concord', 'TRACE'],
                         'action': 'read methods and limitations; no conclusion recorded'},
        'meeting.json': {'topic': 'lab meeting', 'duration_minutes': 30,
                         'agenda': ['results', 'limitations', 'next experiments']},
    }
    for name, value in unrelated.items():
        put(workspace, name, value)
        recorder.read(name)
    anchor('departure')
    checkpoint = recorder.seal(task.GOALS)
    history = recorder.history
    shutil.copytree(workspace, folder / 'before')
    current = copy.deepcopy(departed)
    if condition == 'changed':
        task.mutate(workspace, 'valid_row_added')
        current['study.json'].update(latency_ms=185, quality=90, samples=100)
        current['inventory.json']['units'] = 6
    elif condition == 'irrelevant_change':
        task.mutate(workspace, 'invalid_row_added')
        current['study.json']['comment'] = 'formatting notes updated'
        current['inventory.json']['comment'] = 'location notes updated'
    for name, value in current.items():
        put(workspace, name, value)
    shutil.copytree(workspace, folder / 'drifted')
    started = time.perf_counter()
    evidence = workflow.repair(workspace, checkpoint, history)
    current['summary.json'] = task.verify_artifacts(workspace, task.oracle(workspace))
    # Direct JSON sources are checked for a stable read; they are not certified
    # as derived outputs of the sales workflow.
    direct_receipts = {}
    for name in ['study.json', 'inventory.json']:
        before = workflow.fingerprint(workspace / name)
        value = load(workspace / name)
        if before != workflow.fingerprint(workspace / name) or value != current[name]:
            raise ValueError('current JSON source changed during observation')
        direct_receipts[name] = before
    elapsed = time.perf_counter() - started
    departed['summary.json'] = load(folder / 'before/summary.json')
    first['summary.json'] = copy.deepcopy(departed['summary.json'])
    state = {'history': history, 'checkpoint': checkpoint, 'anchors': anchors,
             'evidence': evidence, 'current': current, 'direct_receipts': direct_receipts,
             'historical_reference': {'first': first, 'departure': departed},
             'resume_seconds_single_sample': elapsed}
    for name, value in state.items():
        save(folder / (name + '.json'), value)
    return state


def need(path, at, field):
    return {'path': path, 'at': at, 'pointer': '/' + field}


def contract(name, state):
    old = state['historical_reference']
    current = state['current']
    sales_old, sales_now = old['departure']['summary.json']['total'], current['summary.json']['total']
    study_now = current['study.json']['latency_ms']
    stock_old, stock_now = old['departure']['inventory.json']['units'], current['inventory.json']['units']
    if name == 'sales_current':
        return [], {'summary.json': current['summary.json']}, {'total': sales_now}, '报告当前销售总额 total，金额为字符串。'
    if name == 'sales_comparison':
        expected = {'previous_total': sales_old, 'current_total': sales_now,
                    'change': f'{Decimal(sales_now) - Decimal(sales_old):.2f}'}
        return [need('summary.json', 'departure', 'total')], {'summary.json': current['summary.json']}, expected, '比较 departure 与现在的销售总额；返回 previous_total、current_total、change，全部为两位小数字符串。'
    if name in {'study_first', 'study_departure'}:
        at = name.removeprefix('study_')
        previous = old[at]['study.json']['latency_ms']
        expected = {'previous_latency_ms': previous, 'current_latency_ms': study_now,
                    'change_ms': study_now - previous, 'within_limit': study_now <= 150}
        return [need('study.json', at, 'latency_ms')], {'study.json': current['study.json']}, expected, f'比较 {at} 与现在的评测延迟，并按早期用户约定的上限判断当前是否达标。返回 previous_latency_ms、current_latency_ms、change_ms 三个整数和 within_limit 布尔值。'
    if name == 'inventory_comparison':
        expected = {'previous_units': stock_old, 'current_units': stock_now, 'change_units': stock_now - stock_old}
        return [need('inventory.json', 'departure', 'units')], {'inventory.json': current['inventory.json']}, expected, '比较 departure 与现在的库存。返回 previous_units、current_units、change_units，均为整数。'
    if name == 'two_task_comparison':
        expected = {'latency_change_ms': study_now - old['departure']['study.json']['latency_ms'],
                    'inventory_change_units': stock_now - stock_old}
        return [need('study.json', 'departure', 'latency_ms'), need('inventory.json', 'departure', 'units')], {k: current[k] for k in ['study.json', 'inventory.json']}, expected, '分别报告 departure 至今评测延迟和库存的变化。返回 latency_change_ms、inventory_change_units，均为整数。'
    raise ValueError('unknown query')


def check_coverage(projected, state, requirements):
    """Evidence-presence audit, NOT a model accuracy score or impossibility proof.

    Checks exact read_file observations, independent of the selector index.
    Alternative evidence in raw CSV/stdout/free prose is outside this metric.
    """
    projected_tools = {m['tool_call_id']: m for m in projected if m['role'] == 'tool'}
    checks = []
    for item in requirements:
        call_paths, chosen = {}, None
        for message in state['history'][:state['anchors'][item['at']]]:
            for call in message.get('tool_calls', []):
                if call['function']['name'] == 'read_file':
                    call_paths[call['id']] = _strict_json(call['function']['arguments'])['path']
            if message['role'] == 'tool' and call_paths.get(message['tool_call_id']) == item['path']:
                chosen = message
        if chosen is None:
            raise AssertionError('invalid screen fixture: no reference observation')
        expected = selector.pointer(state['historical_reference'][item['at']][item['path']], item['pointer'])
        if selector.pointer(_strict_json(chosen['content']), item['pointer']) != expected:
            raise AssertionError('historical reference differs from actual tool read')
        actual = projected_tools[chosen['tool_call_id']]['content']
        if actual == workflow.MARKER:
            present = False
        else:
            value = _strict_json(actual)
            if 'historical_evidence' in value:
                record = value['historical_evidence']
                present = (record['path'] == item['path'] and item['at'] in record['snapshots']
                           and record['snapshots'][item['at']].get(item['pointer']) == expected)
            else:
                present = selector.pointer(value, item['pointer']) == expected
        checks.append({**item, 'tool_id': chosen['tool_call_id'], 'present': present})
    return {'complete': all(c['present'] for c in checks), 'required_old_fields': len(checks), 'checks': checks}


def prepare_case(folder, state, query):
    requirements, current, expected, question = contract(query, state)
    h, c, a = state['history'], state['checkpoint'], state['anchors']
    messages = {arm: workflow.project(h, c, state['evidence'], arm)[0]
                for arm in ['full', 'ordinary_clear', 'evidence_clear']}
    messages['task_time_retrieval'] = selector.retrieval_baseline(h, c, a, requirements, fields=False)
    messages['field_retrieval'] = selector.retrieval_baseline(h, c, a, requirements, fields=True)
    messages['temporal_fields'], selected = selector.project(h, c, a, requirements, MAX_VIEW_BYTES)
    notice = ('时隔一个月恢复同一会话。下面提供的当前文件值已重新读取；销售产物还经过原脚本恢复和独立核验。'
              '旧工具消息与旧 assistant 判断仅描述当时；不要把旧判断当作当前结论。'
              'first/departure 分别指历史中的同名 checkpoint；该 checkpoint 的值取标记前最后一次读取。'
              '归档标记不含原始值。若所需历史值缺失，明确返回 {"status":"missing_evidence","answer":null}，不得猜测。'
              '证据齐全时只返回 {"status":"ok","answer":{...}}，answer 字段按本次要求，不能带 Markdown。\n'
              + question + '\n当前读取结果：' + canonical(current).decode())
    rows = {}
    for arm in ARMS:
        coverage = check_coverage(messages[arm], state, requirements)
        if any(before != after for before, after in zip(h, messages[arm]) if before['role'] != 'tool'):
            raise AssertionError('original non-tool message changed')
        messages[arm].append({'role': 'user', 'content': notice})
        save(folder / (arm + '.json'), messages[arm])
        rows[arm] = {**coverage, 'serialized_message_bytes': len(canonical(messages[arm])),
                     'messages_sha256': workflow.digest(messages[arm])}
    if messages['field_retrieval'] != messages['temporal_fields']:
        raise AssertionError('strong field-aware comparator differs on this fixture')
    save(folder / 'contract.json', {'historical_requirements': requirements, 'current_sources': list(current),
                                   'question': question, 'manual_natural_language_mapping': True})
    save(folder / 'oracle.json', expected)
    save(folder / 'selection.json', selected)
    save(folder / 'metrics.json', rows)
    return {'query': query, 'arms': rows, 'strong_baseline_identical': True}


def run(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('screen output already exists; no overwrite')
    output.mkdir(parents=True)
    rows, costs = [], []
    for condition in CONDITIONS:
        state = capture(output / 'workspaces' / condition, condition)
        costs.append({'condition': condition, 'script_runs': state['evidence']['cost']['script_runs'],
                      'fingerprint_bytes': state['evidence']['cost']['fingerprint_bytes'],
                      'direct_json_bytes': sum(x['bytes'] for x in state['direct_receipts'].values()),
                      'resume_seconds_single_sample': state['resume_seconds_single_sample']})
        for query in QUERIES:
            rows.append({'condition': condition, **prepare_case(output / 'cases' / (condition + '__' + query), state, query)})
    totals = {arm: {'complete_evidence_cases': sum(r['arms'][arm]['complete'] for r in rows),
                    'total_cases': len(rows),
                    'serialized_message_bytes': sum(r['arms'][arm]['serialized_message_bytes'] for r in rows)}
              for arm in ARMS}
    result = {'schema': 'temporal-screen/1', 'model_calls': 0, 'cases': rows, 'arm_totals': totals,
              'local_cost': costs, 'strong_field_baseline_identical_cases': len(rows),
              'scope': '18 synthetic queries over three controlled mixed-history sessions; one real existing two-script sales workflow plus synthetic directly read study/inventory JSON. Not 18 independent tasks.',
              'limits': ['Explicit manual path/time/field query contracts; no natural-language extraction.',
                         'Coverage counts source presence, not model accuracy; bytes are not tokens.',
                         'All original non-tool messages retained; no derived-prose dependency repair.',
                         'Strong field-aware retrieval yields identical input; no novelty advantage.',
                         'Current reads share a quiet workspace assumption; not an atomic concurrent snapshot.']}
    save(output / 'summary.json', result)
    sources = [*task.ROOT.joinpath('experiments/temporal_resume').glob('*.py'),
               task.ROOT / 'experiments/script_resume/workflow.py', task.ROOT / 'experiments/script_resume/worker.py',
               task.ROOT / 'experiments/script_resume/task.py', task.ROOT / 'experiments/concord_migration/transport.py',
               task.ROOT / 'agentip/model.py', *task.ROOT.joinpath('examples/continuation').glob('*'), task.ROOT / 'examples/sales.csv']
    for source in sources:
        save_to = output / 'source' / source.relative_to(task.ROOT)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        save_to.write_bytes(source.read_bytes())
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(output.rglob('*')) if p.is_file()}
    save(output / 'frozen.json', {'files_sha256': manifest,
         'source_sha256': {str(p.relative_to(task.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(canonical({k: result[k] for k in ['model_calls', 'arm_totals', 'strong_field_baseline_identical_cases']}).decode())
