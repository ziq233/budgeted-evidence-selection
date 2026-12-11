"""Postimplementation synthetic transfer checks for nonnumeric task semantics.

Eight registered conditions reuse the frozen resource detector unchanged. They
are constructed mechanism checks, not independently collected natural holdouts.
Business scripts really execute; a separate evaluator checks their outputs.
No model/API calls, ambient environment reads, token estimates, or repairs.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import traceback

from experiments.session_revalidation import resource_resume


ROOT = Path(__file__).resolve().parents[2]
HMAC_KEY = b'PUBLIC-SYNTHETIC-TRANSFER-FIXTURE-KEY-20261011'
CASES = (
    ('manuscript', 'cited_title_changed'),
    ('manuscript', 'unrelated_audit_changed'),
    ('manuscript', 'citation_order_changed'),
    ('manuscript', 'uncited_paper_changed'),
    ('public_api', 'signature_changed'),
    ('public_api', 'comment_only_changed'),
    ('public_api', 'unrelated_sibling_changed'),
    ('public_api', 'future_package_missing'),
)
CODE_ROLES = {
    'experiments/session_revalidation/resource_adapters.py': 'detector dependency',
    'experiments/session_revalidation/resource_resume.py': 'detector dependency',
    'experiments/session_revalidation/resource_resume_cli.py': 'existing CLI reference, not invoked',
    'experiments/session_revalidation/environment_scenarios.py': 'existing stage reference, not invoked',
    'experiments/session_revalidation/environment_transfer_benchmark.py': 'new transfer benchmark',
    'experiments/session_revalidation/test_environment_transfer_benchmark.py': 'new transfer tests',
}
MANUSCRIPT_SOURCE = '''import json
from pathlib import Path
import sqlite3

root = Path(__file__).resolve().parent
plan = json.loads((root / 'manuscript.json').read_text(encoding='utf-8'))
connection = sqlite3.connect((root / 'sources.db').as_uri() + '?mode=ro', uri=True)
connection.execute('PRAGMA query_only=ON')
ordered, paragraphs, seen = [], [], set()
for paragraph in plan['paragraphs']:
    markers = []
    for identifier in paragraph['citations']:
        rows = connection.execute('SELECT author, year, title FROM papers WHERE id = ?', (identifier,)).fetchall()
        if len(rows) != 1:
            raise ValueError('citation must identify exactly one paper')
        author, year, title = rows[0]
        markers.append(f'{author}, {year}')
        if identifier not in seen:
            ordered.append(f'{author} ({year}). {title}.')
            seen.add(identifier)
    paragraphs.append(paragraph['text'] + ' [' + '; '.join(markers) + ']')
connection.close()
document = '# ' + plan['title'] + '\\n\\n' + '\\n\\n'.join(paragraphs) + '\\n\\nReferences\\n' + '\\n'.join(f'{index + 1}. {item}' for index, item in enumerate(ordered)) + '\\n'
print(json.dumps({'r1': ordered, 'r2': document}, ensure_ascii=False, sort_keys=True))
'''
API_SOURCE = '''import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parent
parsed = ast.parse((root / 'api.py').read_text(encoding='utf-8'))
functions = []
for node in parsed.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith('_'):
        parameters = []
        positional = node.args.posonlyargs + node.args.args
        offset = len(positional) - len(node.args.defaults)
        for index, argument in enumerate(positional):
            item = {'name': argument.arg, 'kind': 'positional', 'annotation': ast.unparse(argument.annotation) if argument.annotation else None, 'has_default': index >= offset}
            if index >= offset:
                item['default'] = ast.literal_eval(node.args.defaults[index - offset])
            parameters.append(item)
        for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            item = {'name': argument.arg, 'kind': 'keyword_only', 'annotation': ast.unparse(argument.annotation) if argument.annotation else None, 'has_default': default is not None}
            if default is not None:
                item['default'] = ast.literal_eval(default)
            parameters.append(item)
        functions.append({'name': node.name, 'parameters': parameters, 'returns': ast.unparse(node.returns) if node.returns else None})
print(json.dumps({'r1': functions, 'r2': {'public_functions': functions}}, sort_keys=True))
'''
PUBLIC_MODULE = '''# Public signatures are inspected without importing this module.
def normalize(text: str, mode: int = 1) -> str:
    return text

def summarize(items, *, limit: int = 3) -> list:
    return list(items)[:limit]

def _internal_helper(value):
    raise RuntimeError('private body must never execute')
'''


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: digest(ROOT / name) for name in CODE_ROLES}


def tree(workspace):
    result = {}
    for path in sorted(Path(workspace).rglob('*')):
        if path.is_symlink():
            raise ValueError('fixture contains an unexpected symbolic link')
        relative = path.relative_to(workspace).as_posix()
        if path.is_file():
            st = path.stat()
            result[relative] = {'kind': 'file', 'sha256': digest(path),
                                'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns,
                                'mode': st.st_mode & 0o777}
        elif path.is_dir():
            result[relative] = {'kind': 'directory'}
        else:
            raise ValueError('fixture contains an unexpected special file')
    return result


def assert_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(label + ': ' + repr(actual) + ' != ' + repr(expected))


def expectations(family, condition):
    if (family, condition) not in CASES:
        raise ValueError('unregistered transfer condition')
    changed = condition in ('cited_title_changed', 'citation_order_changed', 'signature_changed')
    review = changed or condition in ('uncited_paper_changed', 'comment_only_changed')
    return {'business_output_changes': changed,
            'results_require_review': ['r1', 'r2'] if review else [],
            'unmet_requirements': ['next_ready'] if condition == 'future_package_missing' else [],
            'conservative_review_expected': review and not changed}


def create_fixture(workspace, family):
    workspace.mkdir()
    (workspace / 'packages').mkdir()
    resources = [{'id': 'task_source', 'kind': 'file', 'path': 'task.py'}]
    if family == 'manuscript':
        (workspace / 'task.py').write_text(MANUSCRIPT_SOURCE, encoding='utf-8')
        dump(workspace / 'manuscript.json', {'title': 'Session restoration study', 'paragraphs': [
            {'text': 'We compare dependency evidence.', 'citations': ['p1', 'p2']}]})
        with closing(sqlite3.connect(workspace / 'sources.db')) as connection, connection:
            connection.execute('CREATE TABLE papers (id TEXT PRIMARY KEY, author TEXT, year INTEGER, title TEXT)')
            connection.execute('CREATE TABLE audit_log (message TEXT)')
            connection.executemany('INSERT INTO papers VALUES (?, ?, ?, ?)', [
                ('p1', 'Chen', 2022, 'Versioned observations'),
                ('p2', 'Singh', 2023, 'Dependency evidence'),
                ('p3', 'Diaz', 2021, 'Unused source')])
        resources += [{'id': 'selected_data', 'kind': 'sqlite_table', 'path': 'sources.db', 'table': 'papers'},
                      {'id': 'task_plan', 'kind': 'file', 'path': 'manuscript.json'}]
        inputs = ['task_source', 'selected_data', 'task_plan']
        requirements = []
    elif family == 'public_api':
        (workspace / 'task.py').write_text(API_SOURCE, encoding='utf-8')
        (workspace / 'api.py').write_text(PUBLIC_MODULE, encoding='utf-8')
        (workspace / 'sibling.py').write_text('UNRELATED = 1\n', encoding='utf-8')
        metadata = workspace / 'packages' / 'reference-publisher-1.0.dist-info'
        metadata.mkdir()
        (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: reference-publisher\nVersion: 1.0\n', encoding='utf-8')
        resources += [{'id': 'selected_data', 'kind': 'file', 'path': 'api.py'},
                      {'id': 'next_package', 'kind': 'package', 'name': 'reference-publisher'}]
        inputs = ['task_source', 'selected_data']
        requirements = [{'id': 'next_ready', 'resource': 'next_package', 'test': 'present'}]
    else:
        raise ValueError('unsupported transfer family')
    return {'schema': resource_resume.SCHEMA, 'provenance': 'caller_declared',
            'resources': resources,
            'results': [{'id': 'r1', 'inputs': inputs, 'parents': []},
                        {'id': 'r2', 'inputs': [], 'parents': ['r1']}],
            'goals': ['r2'], 'requirements': requirements}


def actual(workspace):
    completed = subprocess.run([sys.executable, '-I', '-S', '-B', str(workspace / 'task.py')],
        cwd=workspace, env={}, capture_output=True, text=True, timeout=10, check=True)
    if completed.stderr:
        raise ValueError('fixture business script wrote stderr')
    return {'command': [sys.executable, '-I', '-S', '-B', 'task.py'],
            'stdout': completed.stdout, 'stderr': completed.stderr,
            'result': json.loads(completed.stdout)}


def oracle(workspace, family):
    """Independent evaluator: no detector and no fixture-source execution."""
    if family == 'manuscript':
        plan = json.loads((workspace / 'manuscript.json').read_text())
        connection = sqlite3.connect((workspace / 'sources.db').as_uri() + '?mode=ro', uri=True)
        try:
            connection.execute('PRAGMA query_only=ON')
            catalog = {identifier: (author, year, title) for identifier, author, year, title
                       in connection.execute('SELECT id, author, year, title FROM papers')}
        finally:
            connection.close()
        order = list(dict.fromkeys(identifier for paragraph in plan['paragraphs'] for identifier in paragraph['citations']))
        references = ['{} ({}). {}.'.format(*catalog[identifier]) for identifier in order]
        paragraphs = [paragraph['text'] + ' [' + '; '.join(
            '{}, {}'.format(catalog[identifier][0], catalog[identifier][1]) for identifier in paragraph['citations']) + ']'
            for paragraph in plan['paragraphs']]
        document = '\n\n'.join(['# ' + plan['title'], *paragraphs]) + '\n\nReferences\n'
        document += '\n'.join(str(number) + '. ' + reference for number, reference in enumerate(references, 1)) + '\n'
        return {'r1': references, 'r2': document}
    if family == 'public_api':
        # Fixture signature grammar is deliberately small. Parse definition
        # headers with regex/text, independently of the task's ast.parse logic.
        functions = []
        for line in (workspace / 'api.py').read_text().splitlines():
            match = re.fullmatch(r'def ([A-Za-z_][A-Za-z0-9_]*)\((.*)\)(?: -> ([A-Za-z_][A-Za-z0-9_]*))?:', line)
            if not match or match.group(1).startswith('_'):
                continue
            parameters, kind = [], 'positional'
            for token in match.group(2).split(','):
                token = token.strip()
                if token == '*':
                    kind = 'keyword_only'
                    continue
                declaration, separator, default = token.partition('=')
                name, annotation_separator, annotation = declaration.strip().partition(':')
                item = {'name': name.strip(), 'kind': kind,
                        'annotation': annotation.strip() if annotation_separator else None,
                        'has_default': bool(separator)}
                if separator:
                    item['default'] = json.loads(default.strip())
                parameters.append(item)
            functions.append({'name': match.group(1), 'parameters': parameters, 'returns': match.group(3)})
        return {'r1': functions, 'r2': {'public_functions': functions}}
    raise ValueError('unsupported oracle family')


def mutate(workspace, family, condition):
    if family == 'manuscript':
        if condition in ('cited_title_changed', 'uncited_paper_changed', 'unrelated_audit_changed'):
            with closing(sqlite3.connect(workspace / 'sources.db')) as connection, connection:
                if condition == 'unrelated_audit_changed':
                    connection.execute('INSERT INTO audit_log VALUES (?)', ('independent audit update',))
                else:
                    target = 'p1' if condition == 'cited_title_changed' else 'p3'
                    connection.execute('UPDATE papers SET title = ? WHERE id = ?', ('Revised source title', target))
        elif condition == 'citation_order_changed':
            plan = json.loads((workspace / 'manuscript.json').read_text())
            plan['paragraphs'][0]['citations'] = ['p2', 'p1']
            dump(workspace / 'manuscript.json', plan)
        else:
            raise ValueError('unsupported manuscript mutation')
    elif family == 'public_api':
        if condition == 'signature_changed':
            source = (workspace / 'api.py').read_text()
            assert_equal(source.count('limit: int = 3'), 1, 'signature mutation target')
            (workspace / 'api.py').write_text(source.replace('limit: int = 3', 'limit: int = 5'))
        elif condition == 'comment_only_changed':
            with (workspace / 'api.py').open('a') as stream:
                stream.write('\n# Only explanatory prose changed.\n')
        elif condition == 'unrelated_sibling_changed':
            (workspace / 'sibling.py').write_text('UNRELATED = 2\n')
        elif condition == 'future_package_missing':
            # Relocate only this generated fixture metadata outside declared roots.
            (workspace / 'packages' / 'reference-publisher-1.0.dist-info').rename(workspace / 'archived-dist-info')
        else:
            raise ValueError('unsupported API mutation')
    else:
        raise ValueError('unsupported transfer family')


def keywords():
    return {'python': sys.executable, 'environment': {},
            'package_roots': ['packages'], 'hmac_key': HMAC_KEY}


def run(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('output exists; reruns and overwrites are prohibited')
    output.mkdir(parents=True)
    frozen = code_hashes()
    protocol = {'schema': 'environment-transfer/1', 'study_type': 'postimplementation transfer checks',
        'cases': [{'cell': 'c' + str(index + 1).zfill(2), 'family': family,
                   'condition': condition, 'expectations': expectations(family, condition)}
                  for index, (family, condition) in enumerate(CASES)],
        'code_sha256': frozen, 'code_roles': CODE_ROLES,
        'dependency_provenance': 'caller-declared before mutation; not inferred execution provenance',
        'history': 'full synthetic messages including actual pre-mutation task output; unchanged at check',
        'fixture_key': 'PUBLIC synthetic fixture-only constant in benchmark source; not a secret or usable credential',
        'api_calls_planned': 0, 'provider_token_measurement': False,
        'limits': ['Constructed after detector implementation, not independent natural holdout tasks.',
                   'Only two small nonnumeric task families; eight conditions are not eight independent tasks.',
                   'The synthetic API signature grammar is deliberately small, not a complete Python API analyzer.',
                   'Table/file facts are coarser than business semantics; review may be conservative.',
                   'Only declared dependencies and requirement predicates are covered.',
                   'Business execution, integrity ledgers and artifact writing are outside detector costs.']}
    dump(output / 'protocol.json', protocol)
    prepared = []
    try:
        # Every original workspace, declaration, history and baseline is saved
        # before the first mutation anywhere in this eight-condition run.
        for row in protocol['cases']:
            directory = output / row['cell']
            directory.mkdir()
            workspace = directory / 'workspace'
            manifest = create_fixture(workspace, row['family'])
            dump(directory / 'manifest.json', manifest)
            before_tree = tree(workspace)
            before_actual = actual(workspace)
            before_oracle = oracle(workspace, row['family'])
            assert_equal(before_actual['result'], before_oracle, 'pre-mutation business oracle')
            assert_equal(tree(workspace), before_tree, 'pre-mutation business read-only')
            messages = [{'role': 'user', 'content': 'Resume this local task using the same original conversation.'},
                {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'baseline', 'type': 'function',
                 'function': {'name': 'run_python', 'arguments': '{"path":"task.py"}'}}]},
                {'role': 'tool', 'tool_call_id': 'baseline', 'content': before_actual['stdout']}]
            dump(directory / 'messages.json', messages)
            dump(directory / 'before_actual.json', before_actual)
            dump(directory / 'before_oracle.json', before_oracle)
            dump(directory / 'before_tree.json', before_tree)
            checkpoint = resource_resume.capture(workspace, manifest, messages, **keywords())
            assert_equal(tree(workspace), before_tree, 'capture read-only')
            dump(directory / 'checkpoint.json', checkpoint)
            prepared.append({'cell': row['cell'], 'workspace_tree': before_tree,
                'immutable_sha256': {name: digest(directory / name) for name in
                    ('manifest.json', 'messages.json', 'before_actual.json', 'before_oracle.json', 'before_tree.json', 'checkpoint.json')}})
        dump(output / 'prepared.json', {'all_inputs_prepared_before_any_mutation': True, 'cells': prepared})
        prepared_hash = digest(output / 'prepared.json')
        protocol_hash = digest(output / 'protocol.json')
        records = []
        for row, frozen_case in zip(protocol['cases'], prepared):
            assert_equal(code_hashes(), frozen, 'frozen source integrity')
            directory = output / row['cell']
            workspace = directory / 'workspace'
            assert_equal(tree(workspace), frozen_case['workspace_tree'], 'original workspace integrity')
            for name, expected_hash in frozen_case['immutable_sha256'].items():
                assert_equal(digest(directory / name), expected_hash, 'prepared input integrity')
            manifest = json.loads((directory / 'manifest.json').read_text())
            messages = json.loads((directory / 'messages.json').read_text())
            checkpoint = json.loads((directory / 'checkpoint.json').read_text())
            mutate(workspace, row['family'], row['condition'])
            changed_tree = tree(workspace)
            dump(directory / 'after_mutation_tree.json', changed_tree)
            # Labels and expected outcomes are never parameters to the checker.
            bundle = resource_resume.check(workspace, checkpoint, messages, **keywords())
            assert_equal(tree(workspace), changed_tree, 'check read-only')
            dump(directory / 'bundle.json', bundle)
            (directory / 'notice.txt').write_text(resource_resume.render(bundle) + '\n', encoding='utf-8')
            after_actual = actual(workspace)
            after_oracle = oracle(workspace, row['family'])
            assert_equal(after_actual['result'], after_oracle, 'post-mutation business oracle')
            assert_equal(tree(workspace), changed_tree, 'post-mutation business read-only')
            before_actual = json.loads((directory / 'before_actual.json').read_text())
            differences = sorted(key for key in before_actual['result'] if before_actual['result'][key] != after_actual['result'][key])
            expected = row['expectations']
            assert_equal(bool(differences), expected['business_output_changes'], 'output drift oracle')
            assert_equal(bundle['results_require_review'], expected['results_require_review'], 'declared review oracle')
            assert_equal(bundle['unmet_requirements'], expected['unmet_requirements'], 'execution requirement oracle')
            record = {'cell': row['cell'], 'family': row['family'], 'condition': row['condition'],
                'expectations': expected, 'actual_changed_results': differences,
                'results_require_review': bundle['results_require_review'],
                'changed_resources': bundle['changed_resources'], 'unmet_requirements': bundle['unmet_requirements'],
                'conservative_review_without_output_change': bool(bundle['results_require_review']) and not differences,
                'business_oracles_match': True, 'read_only_checks': True,
                'capture_cost': checkpoint['capture_cost'], 'check_cost': bundle['cost'],
                'model_calls': 0}
            dump(directory / 'after_actual.json', after_actual)
            dump(directory / 'after_oracle.json', after_oracle)
            dump(directory / 'evaluation.json', record)
            records.append(record)
        assert_equal(code_hashes(), frozen, 'final source integrity')
        assert_equal(digest(output / 'protocol.json'), protocol_hash, 'protocol integrity')
        assert_equal(digest(output / 'prepared.json'), prepared_hash, 'prepared manifest integrity')
        for frozen_case in prepared:
            for name, expected_hash in frozen_case['immutable_sha256'].items():
                assert_equal(digest(output / frozen_case['cell'] / name), expected_hash, 'final prepared input integrity')
        costs = {}
        for stage in ('capture', 'check'):
            keys = sorted({name for record in records for name in record[stage + '_cost']})
            costs[stage] = {name: sum(record[stage + '_cost'][name] for record in records) for name in keys}
        summary = {'schema': 'environment-transfer-summary/1',
            'study_type': 'postimplementation transfer checks', 'cases': len(records),
            'task_families': 2, 'contract_matches': len(records), 'business_oracle_matches': len(records),
            'business_output_changed_cases': [row['cell'] for row in records if row['actual_changed_results']],
            'conservative_review_without_output_change': [row['cell'] for row in records if row['conservative_review_without_output_change']],
            'future_requirement_missing_without_historical_output_change': [row['cell'] for row in records if row['unmet_requirements'] and not row['actual_changed_results']],
            'cost': costs, 'read_only_cases': len(records), 'source_integrity_passed': True,
            'prepared_inputs_preserved': True, 'model_calls': 0, 'provider_tokens': None,
            'token_savings_measured': False, 'limitations': protocol['limits']}
        dump(output / 'results.json', records)
        dump(output / 'summary.json', summary)
        dump(output / 'completion.json', {'status': 'complete', 'cases': len(records),
             'protocol_sha256': protocol_hash, 'prepared_sha256': prepared_hash, 'code_sha256': frozen})
        return summary
    except BaseException as exc:
        dump(output / 'failure.json', {'type': type(exc).__name__, 'message': str(exc),
                                      'traceback': traceback.format_exc(), 'model_calls': 0})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.output), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
