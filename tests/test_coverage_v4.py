"""Curated syntax coverage plus real local environment-switch integration; zero API calls."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agentip.eee.v4.commands import classify_command
from agentip.eee.v4.dependencies import analyze_script
from agentip.eee.v4.inline import analyze_inspection
from agentip.eee.v4.checkpoint import capture_task
from agentip.eee.v4.session import TaskSession
from agentip.runtime import Experiment, fork_run
from agentip.tools import ToolExecutor
from scripts.compare_continuation import phase_usage
from test_continuation import A, B, CONFIG, ROOT, ScriptedClient, make_seed, response, tool

INLINE_POSITIVE = [
    ("literal_coercion", "path = str('a.jsonl')\nprint(open(path).read())", ['a.jsonl']),
    ("path_parts", "from pathlib import Path\nprint(Path('.', 'a.jsonl').read_text(encoding='utf-8'))", ['a.jsonl']),
    ("path_division", "from pathlib import Path\np = Path('.') / 'a.jsonl'\nprint(p.read_bytes())", ['a.jsonl']),
    ("path_joinpath", "import pathlib as p\nprint(p.Path('.').joinpath('a.jsonl').read_text())", ['a.jsonl']),
    ("path_open", "from pathlib import Path as P\nwith P('a.jsonl').open('r') as h:\n    print(h.read())", ['a.jsonl']),
    ("json_load", "import json as j\nwith open('config.json') as h:\n    data = j.load(h)\nprint(data['value'])", ['config.json']),
    ("json_loads", "from json import loads, dumps\nprint(dumps(loads(open('config.json').read()), sort_keys=True))", ['config.json']),
    ("json_lines", "import json\nrows = [json.loads(line) for line in open('a.jsonl') if line.strip()]\nprint(len(rows))", ['a.jsonl']),
    ("json_iteration", "import json\ndata = json.loads(open('config.json').read())\nfor key, value in data.items():\n    print(key, value)", ['config.json']),
    ("sha256", "import hashlib\nfrom pathlib import Path\nprint(hashlib.sha256(Path('a.jsonl').read_bytes()).hexdigest())", ['a.jsonl']),
    ("hash_update", "from hashlib import sha256\nh = sha256()\nh.update(open('a.jsonl', 'rb').read())\nprint(h.hexdigest())", ['a.jsonl']),
    ("environment", "import sys, platform\nprint(sys.executable, sys.version, sys.prefix, sys.base_prefix, sys.platform)\nprint(platform.python_version(), platform.system(), platform.machine())", []),
    ("cwd", "import os\nprint(os.getcwd())", []),
    ("directory_pathlib", "from pathlib import Path\nfor p in sorted(Path('.').iterdir()):\n    print(p.name, p.is_file(), p.stat().st_size)", []),
    ("directory_glob", "from pathlib import Path\nfor p in Path('.').glob('*.jsonl'):\n    print(p.name, p.stat().st_size)", []),
    ("directory_rglob", "from pathlib import Path\nfor p in Path('.').rglob('*.jsonl'):\n    print(p.name)", []),
    ("directory_listdir", "import os\nprint(sorted(os.listdir('.')))", []),
    ("stat_literal", "import os.path\nprint(os.path.getsize('a.jsonl'), os.path.isfile('a.jsonl'))", []),
    ("branch_read", "from pathlib import Path\np = Path('config.json')\nif p.exists():\n    print(p.read_text())\nelse:\n    print('absent')", ['config.json']),
    ("format_and_enumerate", "for i, value in enumerate(['one', 'two']):\n    print(f'{i}: {value}')\nprint(sum(n for n in range(3)))", []),
    ("annotated_read", "path: str = 'a.jsonl'\nprint(open(path).read())", ['a.jsonl']),
    ("conditional_data", "print('present' if True else 'absent')", []),
    ("directory_listdir_stat", "import os\nfor name in os.listdir('.'):\n    print(os.path.getsize(os.path.join('.', name)))", []),
    ("inspection_main_guard", "from pathlib import Path\nif __name__ == '__main__':\n    print(Path('a.jsonl').read_text())", ['a.jsonl']),
]

INLINE_NEGATIVE = [
    ("write_mode", "open('a.jsonl', 'w').write('x')"),
    ("update_mode", "open('a.jsonl', 'r+').read()"),
    ("path_write", "from pathlib import Path\nPath('a.jsonl').write_text('x')"),
    ("path_unlink", "from pathlib import Path\nPath('a.jsonl').unlink()"),
    ("path_replace", "from pathlib import Path\nPath('a.jsonl').replace('config.json')"),
    ("print_destination", "print('x', file=open('a.jsonl', 'w'))"),
    ("json_hook", "import json\nprint(json.loads(open('config.json').read(), object_hook=print))"),
    ("json_dump", "import json\njson.dump({}, open('a.jsonl', 'w'))"),
    ("dynamic_cwd", "import os\nprint(open(os.getcwd() + '/a.jsonl').read())"),
    ("dynamic_name", "import os\nprint(open(os.listdir('.')[0]).read())"),
    ("iteration_content_path", "from pathlib import Path\nfor p in Path('.').iterdir():\n    print(p.read_text())"),
    ("parent_traversal", "from pathlib import Path\nprint(Path('../a.jsonl').read_text())"),
    ("absolute_path", "print(open('/etc/passwd').read())"),
    ("glob_escape", "from pathlib import Path\nprint(list(Path('.').glob('../*')))"),
    ("shell", "import subprocess\nsubprocess.run(['ls'])"),
    ("network", "import socket\nsocket.socket()"),
    ("exec", "exec('print(1)')"),
    ("eval", "print(eval('1+1'))"),
    ("custom_function", "def read():\n    return open('a.jsonl').read()\nprint(read())"),
    ("shadow_builtin", "open = print\nopen('a.jsonl')"),
    ("shadow_module", "import os\nos = 'x'\nprint(os)"),
    ("callback_sort", "print(sorted(['x'], key=print))"),
    ("file_callback", "print(open('a.jsonl', opener=print).read())"),
    ("branch_write", "if False:\n    open('a.jsonl', 'w').write('x')\nelse:\n    print('ok')"),
    ("dunder", "print(open('a.jsonl').__class__)"),
    ("environment_lookup", "import os\nprint(os.environ['HOME'])"),
    ("binary_mutation", "import ctypes\nctypes.CDLL('libc.so')"),
]

COMMAND_POSITIVE = [
    ['ls', '-laR', '.'], ['ls', '--', '.'], ['pwd', '-P'], ['which', '-a', 'python', 'python3'],
    ['cat', 'a.jsonl'], ['cat', '-n', 'a.jsonl', 'config.json'], ['cat', '--', 'a.jsonl'],
    ['head', '-n', '2', 'a.jsonl'], ['head', '-c20', 'a.jsonl'], ['tail', '-n1', 'a.jsonl'],
    ['tail', '-c', '20', 'a.jsonl'], ['wc', '-lwc', 'a.jsonl'], ['shasum', '-a', '256', 'a.jsonl'],
    ['shasum', '-a', '512', 'a.jsonl'], ['sha256sum', '-b', 'a.jsonl'],
    ['python', '-V'], ['python3', '--version'], ['python', '-B', '-c', "print(open('a.jsonl').read())"],
    ['python', '-m', 'json.tool', 'config.json'], ['python', '-m', 'json.tool', '--sort-keys', 'config.json'],
    ['python', 'inspect.py'], ['/bin/cat', 'a.jsonl'], ['/usr/bin/wc', '-l', 'a.jsonl'],
]
COMMAND_NEGATIVE = [
    ['sh', '-c', 'cat a.jsonl'], ['./cat', 'a.jsonl'], ['/custom/cat', 'a.jsonl'],
    ['cat', '/etc/passwd'], ['cat', '../a.jsonl'], ['cat'], ['cat', '-'],
    ['cat', '--bad', 'a.jsonl'], ['tail', '-f', 'a.jsonl'], ['head', '-n', 'many', 'a.jsonl'],
    ['head', '-n'], ['ls', '--unknown'], ['shasum', '-c', 'config.json'],
    ['shasum', '-a', '224', 'a.jsonl'], ['sha256sum', '--check', 'config.json'],
    ['python', '-m', 'json.tool', 'config.json', 'result.json'], ['python', '-m', 'unknown', 'config.json'],
    ['python', 'inspect.py', '--out', 'result.json'], ['python', '-c', "open('a.jsonl', 'w')"],
    ['python', '-X', 'dev', '-c', 'print(1)'], ['find', '.', '-exec', 'cat', '{}', ';'],
    ['cat', '.'],
]

DEPENDENCY_POSITIVE = [
    ("main_guard_path", "from pathlib import Path\nif __name__ == '__main__':\n    src = Path('.', 'a.jsonl')\n    dst = Path('.').joinpath('result.json')\n    dst.write_text(src.read_text())", (), ['a.jsonl'], ['result.json']),
    ("path_alias", "from pathlib import Path as P\nsrc = P('.').joinpath('a.jsonl')\nP('.', 'result.json').write_text(src.read_text())", (), ['a.jsonl'], ['result.json']),
    ("option_alias", "import argparse\nfrom pathlib import Path\np = argparse.ArgumentParser()\np.add_argument('-i', '--input', type=Path, default='a.jsonl')\na = p.parse_args()\nPath('result.json').write_text(a.input.read_text())", ['-i', 'config.json'], ['config.json'], ['result.json']),
    ("option_equal", "import argparse\np = argparse.ArgumentParser()\np.add_argument('-i', '--input', type=str, default='a.jsonl')\na = p.parse_args()\nwith open(a.input) as h:\n    text = h.read()\nopen('result.json', 'w').write(text)", ['--input=config.json'], ['config.json'], ['result.json']),
    ("json_from_import", "from json import load\nwith open('config.json') as h:\n    data = load(h)\nopen('result.json', 'w').write(str(data))", (), ['config.json'], ['result.json']),
    ("main_guard_args", "import argparse\nif __name__ == '__main__':\n    p = argparse.ArgumentParser()\n    p.add_argument('-i', '--input', default='a.jsonl')\n    a = p.parse_args()\n    open('result.json', 'w').write(open(a.input).read())", ['-i', 'config.json'], ['config.json'], ['result.json']),
]
DEPENDENCY_NEGATIVE = [
    ("dynamic_branch", "if True:\n    path = 'a.jsonl'\nprint(open(path).read())"),
    ("custom_main", "def main():\n    print(open('a.jsonl').read())\nif __name__ == '__main__':\n    main()"),
    ("positional_args", "import argparse\np = argparse.ArgumentParser()\np.add_argument('input')\na = p.parse_args()\nprint(open(a.input).read())"),
    ("custom_arg_type", "import argparse\np = argparse.ArgumentParser()\np.add_argument('--input', type=int, default='a.jsonl')"),
    ("custom_open", "print(open('a.jsonl', opener=print).read())"),
    ("dynamic_join", "import os\nfrom pathlib import Path\nprint(Path('.').joinpath(os.getenv('INPUT')).read_text())"),
    ("json_hook", "import json\nwith open('config.json') as h:\n    data = json.load(h, object_hook=print)"),
    ("unknown_argument", "import argparse\np = argparse.ArgumentParser()\np.add_argument('--input', default='a.jsonl')\na = p.parse_args()\nprint(open(a.input).read())", ['--unknown', 'config.json']),
]


def fixture_files(workspace):
    (workspace / 'a.jsonl').write_text('{"value": 1}\n')
    (workspace / 'config.json').write_text('{"value": 2}\n')
    (workspace / 'inspect.py').write_text("from pathlib import Path\nprint(Path('a.jsonl').read_text())\n")


def coverage_rows(workspace):
    rows = []
    for name, source, files in INLINE_POSITIVE:
        actual = analyze_inspection(source, workspace)
        rows.append({'domain': 'inline', 'case': name, 'expected': 'supported', 'actual': actual,
            'passed': actual['supported'] and actual['files'] == files})
    for name, source in INLINE_NEGATIVE:
        actual = analyze_inspection(source, workspace)
        rows.append({'domain': 'inline', 'case': name, 'expected': 'unknown', 'actual': actual,
            'passed': not actual['supported'] and bool(actual['reason'])})
    for expected, cases in ((True, COMMAND_POSITIVE), (False, COMMAND_NEGATIVE)):
        for index, argv in enumerate(cases):
            executed = [str(B), *argv[1:]] if argv[0] in ('python', 'python3') else argv
            actual = classify_command(argv, {'ok': True, 'executed_argv': executed}, workspace, B)
            rows.append({'domain': 'command', 'case': f'{expected}-{index}', 'argv': argv,
                'expected': 'supported' if expected else 'unknown', 'actual': actual,
                'passed': actual['supported'] == expected})
    for name, source, argv, inputs, outputs in DEPENDENCY_POSITIVE:
        actual = analyze_script(source, name + '.py', argv)
        rows.append({'domain': 'dependencies', 'case': name, 'expected': 'supported', 'actual': actual,
            'passed': not actual['unknown'] and actual['inputs'] == inputs and actual['outputs'] == outputs})
    for item in DEPENDENCY_NEGATIVE:
        name, source, *argv = item
        actual = analyze_script(source, name + '.py', argv[0] if argv else ())
        rows.append({'domain': 'dependencies', 'case': name, 'expected': 'unknown', 'actual': actual,
            'passed': bool(actual['unknown'])})
    return rows


class CoverageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='agentip-coverage-')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.workspace = self.root / 'inspection'
        self.workspace.mkdir()
        fixture_files(self.workspace)

    def test_curated_syntax_matrix_and_no_analysis_writes(self):
        before = {path.name: path.read_bytes() for path in self.workspace.iterdir()}
        for row in coverage_rows(self.workspace):
            with self.subTest(domain=row['domain'], case=row['case']):
                self.assertTrue(row['passed'], row)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.workspace.iterdir()})

    def test_actual_readonly_commands_have_original_outputs(self):
        # These cases execute locally; classification-only negatives are never executed.
        commands = [argv for argv in COMMAND_POSITIVE if argv[0] in ('cat', 'head', 'tail', 'wc', 'shasum', 'python', 'python3')]
        commands.remove(['python', '-m', 'json.tool', '--sort-keys', 'config.json'])
        commands.remove(['python', '-B', '-c', "print(open('a.jsonl').read())"])
        for argv in commands:
            with self.subTest(argv=argv):
                result = ToolExecutor(B, self.workspace, 20).execute(tool('run_command', argv=argv))
                self.assertTrue(result['ok'], result)
                self.assertTrue(classify_command(argv, result, self.workspace, B)['supported'])
        digest = ToolExecutor(B, self.workspace, 20).execute(tool('run_command',
            argv=['python', '-c', "from pathlib import Path; import hashlib; print(hashlib.sha256(Path('a.jsonl').read_bytes()).hexdigest())"]))
        self.assertEqual(digest['stdout'].strip(), hashlib.sha256((self.workspace / 'a.jsonl').read_bytes()).hexdigest())

    def test_all_supported_inline_examples_execute_and_preserve_content(self):
        before = {path.name: path.read_bytes() for path in self.workspace.iterdir()}
        for name, source, _ in INLINE_POSITIVE:
            with self.subTest(case=name):
                result = ToolExecutor(B, self.workspace, 20).execute(tool('run_command', argv=['python', '-c', source]))
                self.assertTrue(result['ok'], result)
                self.assertTrue(classify_command(['python', '-c', source], result, self.workspace, B)['supported'])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.workspace.iterdir()})

    def test_native_reads_and_standalone_inspections_are_protected_not_stages(self):
        capture = make_seed(self.root)
        source = self.root / 'seed/workspace'
        (source / 'note.txt').write_text('observed input\n')
        (source / 'inspect.py').write_text("from pathlib import Path\nprint(Path('part_b.jsonl').read_text())\n")
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        for action in (tool('read_file', path='note.txt'), tool('read_file', path='inspect.py'),
                       tool('run_command', argv=['python', 'inspect.py'])):
            result = ToolExecutor(A, source, 20).execute(action)
            self.assertTrue(result['ok'], result)
            state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [action]},
                {'role': 'tool', 'tool_call_id': action['id'], 'content': json.dumps(result)}]
        capture = capture_task(state, source)
        self.assertEqual(capture['unknown'], [])
        self.assertEqual(len(capture['steps']), 3)
        self.assertIn('note.txt', capture['protected_files'])
        self.assertIn('inspect.py', capture['sources'])
        fork_run(self.root, 'seed', 'trial')
        target = self.root / 'trial/workspace'
        session = TaskSession(capture, target, B, ['.'], 'sharded-errors-v1')
        session.prepare()
        action = tool('run_command', argv=['python', 'inspect.py'])
        session.before_tool(action)
        result = ToolExecutor(B, target, 20).execute(action)
        session.record_result(action, result)
        self.assertEqual(session.refresh('inspection')['unknown'], [])
        (target / 'note.txt').write_text('external change\n')
        receipt = session.refresh('external_change')
        self.assertIn('protected_file_changed:note.txt', receipt['blocked'])
        self.assertEqual(receipt['ready_commands'], [])

    def test_cat_discovers_observed_business_sources_and_partial_read_does_not(self):
        make_seed(self.root, task='log')
        source = self.root / 'seed/workspace'
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        state['messages'] = state['messages'][:2]  # Replay the same local seed with alternative observed reads.
        for action in (tool('run_command', argv=['cat', 'build_index.py', 'query_errors.py']),
                       tool('run_command', argv=['python', 'build_index.py'])):
            # Build output already exists; retain the actual successful historical build result.
            if json.loads(action['function']['arguments'])['argv'][0] == 'python':
                original = json.loads((self.root / 'seed/checkpoint.json').read_text())
                result = json.loads(original['messages'][-1]['content'])
            else:
                result = ToolExecutor(A, source, 20).execute(action)
            state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [action]},
                {'role': 'tool', 'tool_call_id': action['id'], 'content': json.dumps(result)}]
        capture = capture_task(state, source)
        self.assertEqual(capture['unknown'], [])
        self.assertEqual(capture['order'], ['build_index.py', 'query_errors.py'])
        observation = classify_command(['head', '-n', '1', 'query_errors.py'],
            {'ok': True, 'executed_argv': ['head', '-n', '1', 'query_errors.py']}, source)['observation']
        self.assertFalse(observation['full_content'])

    def test_main_guard_alias_and_python_flags_survive_real_switch(self):
        examples = ROOT / 'examples/log_resume'
        inputs = self.root / 'inputs'
        inputs.mkdir()
        for name in ('build_index.py', 'requests.jsonl'):
            shutil.copy2(examples / name, inputs / name)
        query = (examples / 'query_errors.py').read_text()
        imports, body = query.split('parser = ', 1)
        body = 'parser = ' + body.replace('parser.add_argument("--db",', 'parser.add_argument("-d", "--db", type=Path,')
        (inputs / 'query_errors.py').write_text(imports + "if __name__ == '__main__':\n" +
            '\n'.join('    ' + line if line else '' for line in body.splitlines()) + '\n')
        actions = [tool('read_file', path=name) for name in ('build_index.py', 'query_errors.py')]
        # Query before building fails at the original missing-input check; preserve that failed call.
        actions += [tool('run_command', argv=['python', '-B', 'query_errors.py', '-d', 'index/events.sqlite3']),
                    tool('run_command', argv=['python', 'build_index.py'])]
        Experiment(CONFIG, self.root, ScriptedClient(actions)).start('seed', A, 'offline fixture',
            list(inputs.iterdir()), pause_after_file='index/events.sqlite3')
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        capture = capture_task(state, self.root / 'seed/workspace')
        self.assertEqual(capture['unknown'], [])
        self.assertEqual(capture['steps']['query_errors.py']['python_flags'], ['-B'])
        fork_run(self.root, 'seed', 'trial')
        workspace = self.root / 'trial/workspace'
        (workspace / 'moved').mkdir()
        shutil.move(workspace / 'index/events.sqlite3', workspace / 'moved/events.sqlite3')
        session = TaskSession(capture, workspace, B, ['.'], 'log-summary-v1')
        receipt = session.prepare()
        argv = receipt['ready_commands'][0]['argv']
        self.assertEqual(argv, ['python', '-B', 'query_errors.py', '--db', 'moved/events.sqlite3'])
        action = tool('run_command', argv=argv)
        session.before_tool(action)
        result = ToolExecutor(B, workspace, 20).execute(action)
        self.assertTrue(result['ok'], result)
        session.record_result(action, result)
        receipt = session.refresh('business_execution')
        self.assertTrue(receipt['verification']['passed'], receipt)
        self.assertEqual(receipt['verification']['summary']['total_errors'], 5)

    def test_unsupported_inline_diagnostic_retains_line(self):
        make_seed(self.root)
        source = self.root / 'seed/workspace'
        state = json.loads((self.root / 'seed/checkpoint.json').read_text())
        action = tool('run_command', argv=['python', '-c', "print('ok')\nprint(eval('1+1'))"])
        result = ToolExecutor(A, source, 20).execute(action)
        self.assertTrue(result['ok'])
        state['messages'] += [{'role': 'assistant', 'content': None, 'tool_calls': [action]},
            {'role': 'tool', 'tool_call_id': action['id'], 'content': json.dumps(result)}]
        capture = capture_task(state, source)
        self.assertIn('line_2', capture['unknown_details'][0]['reason'])

    def test_token_phase_boundary_handles_python_prefix_flags(self):
        invocation = tool('run_command', argv=['python', '-B', 'final.py'])
        api = [{'response': response(invocation)}, {'response': response()}]
        events = [{'call': invocation, 'result': {'ok': True, 'executed_argv': [str(B), '-B', 'final.py']}}]
        capture = {'steps': {'final.py': {'outputs': ['incident_summary.json']}}}
        self.assertEqual(phase_usage(api, events, capture),
            {'through_last_business_tokens': 15, 'after_last_business_tokens': 15})

    def test_symlinks_local_modules_and_command_identity_mismatch_stay_unknown(self):
        (self.workspace / 'linked').symlink_to(self.workspace / 'a.jsonl')
        self.assertFalse(analyze_inspection("print(open('linked').read())", self.workspace)['supported'])
        (self.workspace / 'json.py').write_text("raise RuntimeError('never import')\n")
        self.assertFalse(analyze_inspection("import json\nprint(1)", self.workspace)['supported'])
        self.assertFalse(classify_command(['python', '-V'],
            {'ok': True, 'executed_argv': [str(A), '-V']}, self.workspace, B)['supported'])
        self.assertFalse(classify_command(['cat', 'a.jsonl'],
            {'ok': True, 'executed_argv': ['/custom/cat', 'a.jsonl']}, self.workspace)['supported'])


if __name__ == '__main__':
    unittest.main()
