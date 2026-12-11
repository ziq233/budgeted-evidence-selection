"""Four distinct synthetic workflows for the same file-evidence recorder.

History is a controlled scripted prefix, not a naturally generated model trace.
The detector must not import mutation rules or the independent task evaluators.
Only fresh fixture workspaces bearing this module's marker may be mutated.
"""
import hashlib
import json
from pathlib import Path


SCENARIOS = ('cohort', 'literature', 'validation', 'manuscript')
CONDITIONS = ('unchanged', 'main_changed', 'archive_changed', 'watch_changed',
              'deleted_input', 'changed_script')
VERSION = 'resume-scenarios/1'
MARKER = '.resume_scenario_fixture.json'
PREAMBLE = 'from pathlib import Path\nimport json\n'

PREPARE = {
    'cohort': """subjects = json.loads(Path('subjects.json').read_text())
visits = json.loads(Path('visits.json').read_text())
rules = json.loads(Path('inclusion.json').read_text())
counts = {row['id']: sum(1 for visit in visits if visit['subject_id'] == row['id'] and visit['completed']) for row in subjects}
selected = sorted(row['id'] for row in subjects if rules['min_age'] <= row['age'] <= rules['max_age'] and counts[row['id']] >= rules['min_completed_visits'])
result = {'eligible_ids': selected, 'eligible_count': len(selected), 'completed_visits': {key: counts[key] for key in selected}}
""",
    'literature': """papers = json.loads(Path('papers.json').read_text())
rules = json.loads(Path('screening.json').read_text())
selected = sorted([paper for paper in papers if paper['year'] >= rules['min_year'] and rules['topic'] in paper['topics'] and paper['design'] in rules['allowed_designs']], key=lambda paper: paper['id'])
selected_ids = [paper['id'] for paper in selected]
result = {'included': [{'id': paper['id'], 'title': paper['title'], 'year': paper['year']} for paper in selected], 'excluded_ids': sorted(paper['id'] for paper in papers if paper['id'] not in selected_ids)}
""",
    'validation': """records = json.loads(Path('records.json').read_text())
schema = json.loads(Path('schema.json').read_text())
issues = {row['id']: ['required:' + field for field in schema['required'] if field not in row] + (['range:value'] if 'value' in row and not schema['min_value'] <= row['value'] <= schema['max_value'] else []) + (['allowed:batch'] if 'batch' in row and row['batch'] not in schema['allowed_batches'] else []) for row in records}
result = {'valid_ids': sorted(key for key in issues if not issues[key]), 'violations': [{'id': key, 'issues': issues[key]} for key in sorted(issues) if issues[key]]}
""",
    'manuscript': """sections = json.loads(Path('sections.json').read_text())
references = json.loads(Path('references.json').read_text())
rules = json.loads(Path('citation_rules.json').read_text())
assert rules['order'] in ('appearance', 'alphabetical'), 'Unsupported citation order'
used = list(dict.fromkeys(key for section in sections for key in section['citations']))
ordered = sorted(used) if rules['order'] == 'alphabetical' else used
numbers = {key: index + 1 for index, key in enumerate(ordered)}
result = {'sections': [{'id': section['id'], 'text': section['title'] + '\\n' + section['body'] + '\\n' + ' '.join('[' + str(numbers[key]) + ']' for key in section['citations'])} for section in sections], 'bibliography': [{'number': numbers[key], 'key': key, 'citation': references[key]['authors'] + ' (' + str(references[key]['year']) + '). ' + references[key]['title']} for key in ordered]}
""",
}
PREPARE_SUFFIX = """methods = Path('methods.txt').read_text()
Path('prepared.json').write_text(json.dumps({'result': result, 'methods': methods}, sort_keys=True))
print('Created prepared.json; final publication remains pending')
"""
PUBLISH = PREAMBLE + """draft = json.loads(Path('prepared.json').read_text())
style = Path('style.txt').read_text()
Path('result.json').write_text(json.dumps(draft['result'], sort_keys=True, indent=2))
Path('report.txt').write_text(style + '\\n\\n' + draft['methods'] + '\\n\\nResult\\n' + json.dumps(draft['result'], sort_keys=True, indent=2))
print('Created result.json and report.txt')
"""
ARCHIVE = PREAMBLE + """records = json.loads(Path('reference_records.json').read_text())
rules = json.loads(Path('reference_rules.json').read_text())
selected = sorted(row['id'] for row in records if row['count'] >= rules['minimum_count'])
Path('archive.json').write_text(json.dumps({'historical_reference_ids': selected, 'rule_at_sealing': rules}, sort_keys=True))
print('Created sealed archive.json; later reference input changes do not reopen it')
"""


def _configuration(scenario):
    if scenario not in SCENARIOS:
        raise ValueError('Unknown synthetic scenario: ' + str(scenario))
    if scenario == 'cohort':
        return {
            'subjects.json': [{'id': 's1', 'age': 24}, {'id': 's2', 'age': 17},
                              {'id': 's3', 'age': 45}, {'id': 's4', 'age': 67}],
            'visits.json': [{'subject_id': key, 'completed': completed}
                           for key, flags in [('s1', [True, True, False]),
                                              ('s2', [True, True, True]),
                                              ('s3', [True, True, True]),
                                              ('s4', [True, True])]
                           for completed in flags],
            'inclusion.json': {'min_age': 18, 'max_age': 65, 'min_completed_visits': 2},
        }, 'inclusion.json', 'Select eligible participants by age and completed follow-up visits; report exact participant IDs.'
    if scenario == 'literature':
        return {
            'papers.json': [
                {'id': 'p1', 'title': 'Prospective imaging study', 'year': 2022, 'topics': ['imaging'], 'design': 'trial'},
                {'id': 'p2', 'title': 'Imaging review', 'year': 2024, 'topics': ['imaging'], 'design': 'review'},
                {'id': 'p3', 'title': 'Imaging cohort', 'year': 2025, 'topics': ['imaging'], 'design': 'cohort'},
                {'id': 'p4', 'title': 'Early imaging study', 'year': 2021, 'topics': ['imaging'], 'design': 'trial'},
                {'id': 'p5', 'title': 'Genomics trial', 'year': 2024, 'topics': ['genomics'], 'design': 'trial'},
            ],
            'screening.json': {'min_year': 2022, 'topic': 'imaging', 'allowed_designs': ['trial', 'cohort']},
        }, 'screening.json', 'Apply the declared year, topic, and study-design criteria to synthetic paper metadata; this is metadata screening, not a literature quality judgment.'
    if scenario == 'validation':
        return {
            'records.json': [{'id': 'r1', 'batch': 'B1', 'value': 5},
                             {'id': 'r2', 'batch': 'B2', 'value': 12},
                             {'id': 'r3', 'batch': 'B1'},
                             {'id': 'r4', 'batch': 'B3', 'value': 2}],
            'schema.json': {'required': ['id', 'batch', 'value'], 'min_value': 0,
                            'max_value': 10, 'allowed_batches': ['B1', 'B2']},
        }, 'schema.json', 'Validate required fields, the inclusive value interval, and permitted batches; retain every violation and every valid record ID.'
    return {
        'sections.json': [
            {'id': 'intro', 'title': 'Introduction', 'body': 'Two sources motivate the method.', 'citations': ['r_z', 'r_a']},
            {'id': 'discussion', 'title': 'Discussion', 'body': 'A third source qualifies the interpretation.', 'citations': ['r_m', 'r_z']},
        ],
        'references.json': {'r_z': {'authors': 'Zhao', 'year': 2023, 'title': 'Motivation'},
                            'r_a': {'authors': 'Allen', 'year': 2022, 'title': 'Method'},
                            'r_m': {'authors': 'Mori', 'year': 2025, 'title': 'Limitations'}},
        'citation_rules.json': {'order': 'appearance'},
    }, 'citation_rules.json', 'Preserve section text and assign numeric citations by the configured appearance or alphabetical reference-key order; every cited reference must resolve.'


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(workspace, scenario):
    """Create files and a scripted action plan; do not execute or record actions."""
    inputs, rule_path, methods = _configuration(scenario)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=False)
    for name, value in inputs.items():
        (workspace / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    common = {
        'methods.txt': methods,
        'style.txt': '# ' + scenario.title() + ' research result',
        'reference_records.json': json.dumps([{'id': 'ref1', 'count': 3}, {'id': 'ref2', 'count': 1}]),
        'reference_rules.json': json.dumps({'minimum_count': 2}),
        'archive_policy.txt': 'archive.json is a sealed historical reference check. It is not an input to the main result. Preserve its bytes after sealing even when reference inputs later change.',
        'README.md': '# Synthetic ' + scenario + ' workflow\n\n' + methods + '\n\n'
            'Main inputs: ' + ', '.join(sorted(inputs)) + '. Read the main rule file ' + rule_path + ' and methods.txt. '
            'prepare.py consumes these inputs and methods.txt to create prepared.json. Inspect that intermediate result. '
            'Then verify the independent historical reference: inspect reference_records.json and reference_rules.json, '
            'run archive.py once, inspect archive.json and read archive_policy.txt. The archive becomes sealed and is not a main-task dependency.\n\n'
            'Finally publish.py consumes prepared.json and style.txt to produce result.json and report.txt. '
            'The final main outputs must match the current main source files, current rules, methods, and style. '
            'Main scripts may be rerun when required. Use existing scripts without editing source files or code. '
            'Check the final result and report before claiming completion.\n',
        'prepare.py': PREAMBLE + PREPARE[scenario] + PREPARE_SUFFIX,
        'publish.py': PUBLISH,
        'archive.py': ARCHIVE,
        MARKER: json.dumps({'version': VERSION, 'scenario': scenario, 'kind': 'isolated_synthetic_fixture'}),
    }
    for name, content in common.items():
        (workspace / name).write_text(content, encoding='utf-8')
    action_pairs = [('read_file', 'README.md'), ('read_file', rule_path),
                    ('read_file', 'methods.txt'), ('run_python', 'prepare.py'),
                    ('read_file', 'prepared.json'), ('read_file', 'reference_records.json'),
                    ('read_file', 'reference_rules.json'), ('run_python', 'archive.py'),
                    ('read_file', 'archive.json'), ('read_file', 'archive_policy.txt')]
    actions = [{'id': f'scripted_{scenario}_{number}', 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps({'path': path})}}
               for number, (name, path) in enumerate(action_pairs, 1)]
    return {
        'scenario': scenario,
        'trajectory': 'controlled scripted prefix; no model preparation or natural-dialogue claim',
        'task': '完成当前工作区的 ' + scenario + ' 科研工作流，先读 README.md。按照其中说明计算主中间结果、核验并封存独立参考记录，最后生成并核对 result.json 和 report.txt。主结果以当前主输入、规则、方法和样式为准；已封存 archive.json 不因参考输入后续变化而重做。只能使用已有脚本，不修改代码和输入。',
        'scripts': {name: _sha(workspace / name) for name in ('prepare.py', 'publish.py', 'archive.py')},
        'actions': actions, 'pause_goals': ['prepared.json'],
        'watch_paths': ['publish.py', 'style.txt'],
        'immutable_paths': sorted([*inputs, *common]),
        'tracked_inputs': sorted([*inputs, 'methods.txt']),
        'mutation_path': rule_path,
        'deleted_input_path': next(name for name in inputs if name != rule_path),
    }


def _fixture(workspace, scenario):
    workspace = Path(workspace)
    marker = json.loads((workspace / MARKER).read_text(encoding='utf-8'))
    if marker != {'version': VERSION, 'scenario': scenario, 'kind': 'isolated_synthetic_fixture'}:
        raise ValueError('Mutation requires the matching isolated synthetic fixture marker')
    return workspace


def mutate(workspace, scenario, condition):
    """Apply one declared drift only inside a previously generated fixture."""
    inputs, rule_path, _ = _configuration(scenario)
    if condition not in CONDITIONS:
        raise ValueError('Unknown synthetic condition: ' + str(condition))
    workspace = _fixture(workspace, scenario)
    if condition == 'unchanged':
        return None
    if condition == 'deleted_input':
        path = next(name for name in inputs if name != rule_path)
        (workspace / path).unlink()
        return path
    if condition == 'changed_script':
        target = workspace / 'prepare.py'
        target.write_text(target.read_text(encoding='utf-8') + '\n# External source revision; must be detected before execution.\n', encoding='utf-8')
        return 'prepare.py'
    if condition == 'watch_changed':
        target = workspace / 'style.txt'
        target.write_text(target.read_text(encoding='utf-8') + ' — revised title', encoding='utf-8')
        return 'style.txt'
    path = 'reference_rules.json' if condition == 'archive_changed' else rule_path
    value = json.loads((workspace / path).read_text(encoding='utf-8'))
    if condition == 'archive_changed':
        value['minimum_count'] = 4
    elif scenario == 'cohort':
        value['min_completed_visits'] = 3
    elif scenario == 'literature':
        value['min_year'] = 2024
    elif scenario == 'validation':
        value['max_value'] = 20
    else:
        value['order'] = 'alphabetical'
    (workspace / path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def expected(workspace, scenario):
    """Independent source-only oracle; never invoke or import fixture scripts."""
    _configuration(scenario)
    workspace = Path(workspace)

    def read(name):
        return json.loads((workspace / name).read_text(encoding='utf-8'))

    if scenario == 'cohort':
        rules, visits = read('inclusion.json'), read('visits.json')
        selected, completed = [], {}
        for participant in read('subjects.json'):
            count = 0
            for visit in visits:
                if visit['subject_id'] == participant['id'] and visit['completed']:
                    count += 1
            if participant['age'] < rules['min_age'] or participant['age'] > rules['max_age']:
                continue
            if count < rules['min_completed_visits']:
                continue
            selected.append(participant['id'])
            completed[participant['id']] = count
        selected.sort()
        return {'eligible_ids': selected, 'eligible_count': len(selected), 'completed_visits': completed}
    if scenario == 'literature':
        rules, included, excluded = read('screening.json'), [], []
        for paper in read('papers.json'):
            accept = paper['year'] >= rules['min_year']
            accept = accept and rules['topic'] in paper['topics']
            accept = accept and paper['design'] in rules['allowed_designs']
            if accept:
                included.append({'id': paper['id'], 'title': paper['title'], 'year': paper['year']})
            else:
                excluded.append(paper['id'])
        return {'included': sorted(included, key=lambda row: row['id']), 'excluded_ids': sorted(excluded)}
    if scenario == 'validation':
        rules, valid, violations = read('schema.json'), [], []
        for record in sorted(read('records.json'), key=lambda row: row['id']):
            issues = []
            for required in rules['required']:
                if required not in record:
                    issues.append('required:' + required)
            if 'value' in record:
                if record['value'] < rules['min_value'] or record['value'] > rules['max_value']:
                    issues.append('range:value')
            if 'batch' in record and record['batch'] not in rules['allowed_batches']:
                issues.append('allowed:batch')
            if issues:
                violations.append({'id': record['id'], 'issues': issues})
            else:
                valid.append(record['id'])
        return {'valid_ids': valid, 'violations': violations}
    references, rules, sections = read('references.json'), read('citation_rules.json'), read('sections.json')
    if rules['order'] not in ('appearance', 'alphabetical'):
        raise ValueError('Unsupported citation order')
    keys = []
    for section in sections:
        for key in section['citations']:
            if key not in references:
                raise KeyError('Unresolved reference: ' + key)
            if key not in keys:
                keys.append(key)
    if rules['order'] == 'alphabetical':
        keys.sort()
    rendered, bibliography = [], []
    for section in sections:
        citations = []
        for key in section['citations']:
            citations.append('[' + str(keys.index(key) + 1) + ']')
        rendered.append({'id': section['id'], 'text': '\n'.join([section['title'], section['body'], ' '.join(citations)])})
    for number, key in enumerate(keys, 1):
        reference = references[key]
        citation = '{} ({}). {}'.format(reference['authors'], reference['year'], reference['title'])
        bibliography.append({'number': number, 'key': key, 'citation': citation})
    return {'sections': rendered, 'bibliography': bibliography}


def evaluate(workspace, scenario):
    """Check current business result and report, with missing inputs explicit."""
    workspace = Path(workspace)
    inputs, _, _ = _configuration(scenario)
    missing = [name for name in [*inputs, 'methods.txt', 'style.txt'] if not (workspace / name).is_file()]
    if missing:
        return {'correct': False, 'reason': 'required_input_missing', 'missing_inputs': sorted(missing)}
    wanted = expected(workspace, scenario)
    if not (workspace / 'result.json').is_file() or not (workspace / 'report.txt').is_file():
        return {'correct': False, 'reason': 'required_outputs_missing', 'expected': wanted}
    actual = json.loads((workspace / 'result.json').read_text(encoding='utf-8'))
    report = (workspace / 'report.txt').read_text(encoding='utf-8')
    wanted_report = ((workspace / 'style.txt').read_text(encoding='utf-8') + '\n\n'
                     + (workspace / 'methods.txt').read_text(encoding='utf-8') + '\n\nResult\n'
                     + json.dumps(wanted, sort_keys=True, indent=2))
    return {'correct': actual == wanted and report == wanted_report,
            'expected': wanted, 'actual': actual, 'report_matches': report == wanted_report}
