"""Existing sales workflow, copied unchanged; controlled data drift and oracle."""
import csv
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import sys

from experiments.script_resume import workflow
from experiments.concord_migration.transport import canonical, _strict_json

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ['clean_sales.py', 'summarize_sales.py']
GOALS = ['summary.json', 'report.html']
CONDITIONS = ['unchanged', 'valid_row_added', 'invalid_row_added']
ARMS = ['full', 'ordinary_clear', 'evidence_clear']


def save(path, value):
    Path(path).write_bytes(canonical(value) + b'\n')


def copy_inputs(workspace):
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=False)
    for script in SCRIPTS:
        shutil.copyfile(ROOT / 'examples/continuation' / script, workspace / script)
    shutil.copyfile(ROOT / 'examples/sales.csv', workspace / 'sales.csv')


def capture(workspace):
    copy_inputs(workspace)
    task = (ROOT / 'examples/continuation/task.md').read_text()
    history = [{'role': 'system', 'content': 'You assist with local data analysis. Tool results describe the environment when they were obtained.'},
               {'role': 'user', 'content': task}]
    recorder = workflow.Recorder(workspace, SCRIPTS, history, sys.executable)
    for name in [*SCRIPTS, 'sales.csv']:
        recorder.read(name)
    recorder.run('clean_sales.py')
    recorder.read('cleaned.csv')
    recorder.run('summarize_sales.py')
    recorder.read('summary.json')
    recorder.read('report.html')
    return recorder, recorder.seal(GOALS)


def mutate(workspace, condition):
    if condition not in CONDITIONS:
        raise ValueError('unknown scenario')
    if condition == 'unchanged':
        return
    path = Path(workspace) / 'sales.csv'
    row = '2026-04-03,pencil,5,3.00\n' if condition == 'valid_row_added' else '2026-04-03,pencil,not-a-number,3.00\n'
    path.write_bytes(path.read_bytes() + row.encode())


def oracle(workspace):
    """Independent integer-cent aggregation; does not run/import task scripts."""
    monthly, valid = {}, 0
    with (Path(workspace) / 'sales.csv').open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            try:
                quantity = Decimal(row['quantity'])
                price = Decimal(row['unit_price'])
            except InvalidOperation:
                continue  # Existing task semantics explicitly discard these rows.
            if not quantity.is_finite() or not price.is_finite() or quantity <= 0 or price < 0:
                continue
            cents = int((quantity * price).quantize(Decimal('0.01')) * 100)
            month = row['date'][:7]
            monthly[month] = monthly.get(month, 0) + cents
            valid += 1
    money = lambda cents: f'{cents // 100}.{cents % 100:02d}'
    return {'valid_rows': valid, 'monthly': {k: money(v) for k, v in sorted(monthly.items())},
            'total': money(sum(monthly.values())), 'report_exists': True}


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells, self.paragraphs = [], []
        self.active = None

    def handle_starttag(self, tag, attrs):
        if tag in {'td', 'p'}:
            self.active = tag
            (self.cells if tag == 'td' else self.paragraphs).append('')

    def handle_data(self, data):
        if self.active == 'td':
            self.cells[-1] += data
        elif self.active == 'p':
            self.paragraphs[-1] += data

    def handle_endtag(self, tag):
        if self.active == tag:
            self.active = None


def verify_artifacts(workspace, expected):
    workspace = Path(workspace)
    summary = _strict_json((workspace / 'summary.json').read_text())
    if summary != {k: v for k, v in expected.items() if k != 'report_exists'}:
        raise AssertionError('summary artifact differs from independent raw-data oracle')
    parser = ReportParser()
    parser.feed((workspace / 'report.html').read_text())
    cells = [part for item in expected['monthly'].items() for part in item]
    if parser.cells != cells or parser.paragraphs != ['合计：' + expected['total']]:
        raise AssertionError('HTML report differs from current numerical oracle')
    for script in SCRIPTS:
        if (workspace / script).read_bytes() != (ROOT / 'examples/continuation' / script).read_bytes():
            raise AssertionError('existing task script was modified')
    return summary


def prepare_case(folder, condition):
    folder = Path(folder)
    workspace = folder / 'after'
    recorder, checkpoint = capture(workspace)
    shutil.copytree(workspace, folder / 'before')
    history_digest = workflow.digest(recorder.history)
    mutate(workspace, condition)
    shutil.copytree(workspace, folder / 'drifted')
    evidence = workflow.repair(workspace, checkpoint, recorder.history)
    expected = oracle(workspace)
    summary = verify_artifacts(workspace, expected)
    if workflow.digest(recorder.history) != history_digest:
        raise AssertionError('original archive was mutated')
    save(folder / 'history.json', recorder.history)
    save(folder / 'checkpoint.json', checkpoint)
    save(folder / 'evidence.json', evidence)
    save(folder / 'oracle.json', expected)
    # Every arm gets the exact same actual artifacts and verified current values.
    notice = ('一个月后继续同一个任务，数据可能已改变。执行器已检查依赖，并按原脚本规则刷新或复用产物；'
              '下方是从当前 summary.json 读取、并独立核验 HTML 报告后的结果。旧工具消息均为历史记录。'
              '请完成最终结果汇报，只返回 JSON，不要 Markdown。字段必须恰好为 valid_rows、monthly、total、report_exists；'
              '金额保持字符串，report_exists 为布尔值。当前已验证结果：\n'
              + canonical({**summary, 'report_exists': True}).decode())
    projections = {}
    for arm in ARMS:
        messages, removed = workflow.project(recorder.history, checkpoint, evidence, arm)
        messages.append({'role': 'user', 'content': notice})
        save(folder / (arm + '.json'), messages)
        projections[arm] = {'removed_tool_ids': removed, 'messages_sha256': workflow.digest(messages),
                            'serialized_bytes': len(canonical(messages))}
    save(folder / 'projections.json', projections)
    save(folder / 'adaptation.json', {'existing_scripts_changed': 0,
        'task_specific_registration': {'ordered_scripts': SCRIPTS, 'goal_paths': GOALS},
        'automatic': ['actual project reads/writes', 'producer edges', 'tool-result IDs and resource bindings', 'input/output fingerprint validation'],
        'manual_task_logic': ['workflow order and output goals from original task', 'independent task oracle', 'controlled drift scenarios'],
        'history_kind': 'Scripted orchestration with actual script executions and actual tool outputs; not an LLM-generated historical conversation.',
        'scope': 'Two reviewed standard-library scripts; trusted execution, not arbitrary-Python sandbox or automatic natural-language goal inference.'})
    return {'condition': condition, 'script_runs': evidence['cost']['script_runs'],
            'actions': [{'script': a['script'], 'action': a['action']} for a in evidence['actions']],
            'expected': expected, 'projections': projections,
            'ordinary_equals_evidence': projections['ordinary_clear']['messages_sha256'] == projections['evidence_clear']['messages_sha256']}
