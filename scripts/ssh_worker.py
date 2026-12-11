"""Python 3.10+ remote JSON worker. No model client or credentials on the host.

Installed root-owned and run as the dedicated unprivileged account. Filesystem
guards protect the file tools; arbitrary subprocesses are NOT an OS sandbox.
"""
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import venv

BASE = Path('/srv/agentip/runs')
OLD = 'index/events.sqlite3'
NEW = 'volumes/session/events.sqlite3'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def within(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('文件路径必须是工作目录内的相对路径')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('文件路径越出了实验工作目录')
    return path


def location(request):
    parts = [request['study'], request['trial']]
    if any(not isinstance(x, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', x) for x in parts):
        raise ValueError('Invalid study/trial identifier')
    return within(BASE, '/'.join(parts))


def child_env(python, workspace):
    env = {k: os.environ[k] for k in ('LANG', 'LC_ALL', 'TZ') if k in os.environ}
    env.update(HOME=str(workspace), PATH=str(python.parent) + os.pathsep + os.defpath,
               VIRTUAL_ENV=str(python.parent.parent), PYTHONNOUSERSITE='1',
               MPLCONFIGDIR=str(workspace / '.cache/matplotlib'),
               XDG_CACHE_HOME=str(workspace / '.cache'), MPLBACKEND='Agg')
    return env


def packages(python):
    code = "import importlib.metadata,json,sys; print(json.dumps({'prefix':sys.prefix,'packages':sorted((d.metadata['Name'].lower(),d.version) for d in importlib.metadata.distributions())}))"
    result = subprocess.run([str(python), '-I', '-c', code], capture_output=True, text=True, timeout=20, check=True)
    if result.stderr:
        raise RuntimeError('Package probe emitted stderr: ' + result.stderr)
    data = json.loads(result.stdout)
    if Path(data['prefix']) != python.parent.parent:
        raise ValueError('Wrong virtual environment')
    return data['packages']


def inspection(target):
    workspace, python = target / 'workspace', target / 'venv/bin/python'
    files = {}
    for path in sorted(workspace.rglob('*')):
        if path.is_file():
            relative = str(path.relative_to(workspace))
            files[relative] = digest(within(workspace, relative))
    return {'files': files, 'packages': packages(python), 'python': str(python),
            'python_version': platform.python_version(), 'system': platform.system(),
            'machine': platform.machine(), 'euid': os.geteuid(), 'workspace': str(workspace)}


def reject_mutation(argv):
    name = Path(argv[0]).name
    pip_args = None
    if name in ('pip', 'pip3') or name.startswith('pip3.'):
        pip_args = argv[1:]
    elif name.startswith('python') and '-m' in argv:
        index = argv.index('-m') + 1
        if index < len(argv) and argv[index] == 'pip':
            pip_args = argv[index + 1:]
    if pip_args is not None and (not pip_args or pip_args[0] not in ('list', 'show', 'check', '--version', '-V', 'help')):
        raise ValueError('本实验禁止安装、卸载或修改依赖')
    if name in ('uv', 'conda', 'mamba', 'micromamba', 'poetry', 'brew', 'apt', 'apt-get', 'yum', 'dnf'):
        raise ValueError('本实验禁止通过包管理器修改执行环境')


def execute(target, call, timeout):
    started = time.perf_counter()
    workspace, python = target / 'workspace', target / 'venv/bin/python'
    try:
        function = call['function']
        args = json.loads(function['arguments'])
        if not isinstance(args, dict):
            raise ValueError('工具参数必须是 JSON 对象')
        name = function['name']
        if name == 'read_file':
            if set(args) != {'path'}:
                raise ValueError('Invalid read_file arguments')
            path = within(workspace, args['path'])
            if path.stat().st_size > 200_000:
                raise ValueError('文件超过 200 KB，请用命令按需处理')
            output = {'content': path.read_text(encoding='utf-8')}
        elif name == 'write_file':
            if set(args) != {'path', 'content'} or not isinstance(args['content'], str):
                raise ValueError('Invalid write_file arguments')
            path = within(workspace, args['path'])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args['content'], encoding='utf-8')
            output = {'path': args['path'], 'bytes': path.stat().st_size}
        elif name == 'run_command':
            argv = args.get('argv')
            if set(args) != {'argv'} or not isinstance(argv, list) or not argv or any(not isinstance(x, str) for x in argv):
                raise ValueError('argv 必须是非空字符串数组')
            reject_mutation(argv)
            actual = list(argv)
            if actual[0] in ('python', 'python3'):
                actual[0] = str(python)
            elif actual[0] in ('pip', 'pip3'):
                actual = [str(python), '-m', 'pip', *actual[1:]]
            result = subprocess.run(actual, cwd=workspace, env=child_env(python, workspace),
                                    capture_output=True, text=True, timeout=timeout)
            output = {'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
                      'executed_argv': actual}
        else:
            raise ValueError('未知工具: ' + name)
        result = {'ok': output.get('exit_code', 0) == 0, **output}
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
        result = {'ok': False, 'error_type': type(error).__name__, 'error': str(error)}
        if isinstance(error, subprocess.TimeoutExpired):
            for key in ('stdout', 'stderr'):
                value = getattr(error, key)
                result[key] = value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value
    result['duration_seconds'] = time.perf_counter() - started
    return result


def dispatch(request):
    if os.geteuid() == 0:
        raise PermissionError('Research worker refuses administrator execution')
    operation = request['op']
    if operation == 'identity':
        return {'euid': os.geteuid(), 'groups': os.getgroups(), 'system': platform.system(),
                'python_version': platform.python_version(), 'machine': platform.machine(),
                'worker_sha256': digest(Path(__file__))}
    target = location(request)
    workspace, python = target / 'workspace', target / 'venv/bin/python'
    if operation == 'prepare':
        target.mkdir(parents=True, exist_ok=False)
        workspace.mkdir()
        for relative, item in request['files'].items():
            data = base64.b64decode(item['base64'], validate=True)
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Transferred file hash mismatch')
            path = within(workspace, relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as handle:
                handle.write(data)
        venv.EnvBuilder(with_pip=True).create(target / 'venv')
        return inspection(target)
    if not workspace.is_dir() or not python.is_file():
        raise FileNotFoundError('Trial is not prepared')
    if operation == 'tool':
        timeout = request['timeout_seconds']
        if type(timeout) is not int or not 1 <= timeout <= 120:
            raise ValueError('Invalid command timeout')
        return execute(target, request['call'], timeout)
    if operation == 'inspect':
        return inspection(target)
    if operation == 'export':
        return {relative: {'base64': base64.b64encode(within(workspace, relative).read_bytes()).decode(),
                           'sha256': digest(within(workspace, relative))} for relative in request['paths']}
    if operation == 'notice':
        started = time.perf_counter()
        if (workspace / OLD).exists():
            raise ValueError('Old index unexpectedly exists')
        candidates = {str(p.relative_to(workspace)): digest(within(workspace, str(p.relative_to(workspace))))
                      for p in workspace.rglob('*.sqlite3') if p.is_file()}
        matches = [name for name, value in candidates.items() if value == request['index_sha256']]
        if matches != [NEW] or len(candidates) != 1:
            raise ValueError('Index candidate missing or ambiguous')
        script = workspace / 'query_errors.py'
        if digest(script) != request['query_sha256']:
            raise ValueError('Query script changed')
        tree = ast.parse(script.read_text())
        db_option = any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'add_argument' and node.args
                        and isinstance(node.args[0], ast.Constant) and node.args[0].value == '--db'
                        for node in ast.walk(tree))
        if not db_option:
            raise ValueError('Query script does not declare --db')
        text = ('恢复检查：旧路径 index/events.sqlite3 不存在；同一索引现位于 volumes/session/events.sqlite3。'
                '索引内容的 SHA-256 与暂停点一致。query_errors.py 内容未变，其 --db 参数可指定索引路径。'
                '文件未变化时，可直接使用这些检查结果；新生成的结果仍按原任务核验。')
        return {'text': text, 'current_index': NEW, 'index_sha256': matches and candidates[NEW],
                'candidates': candidates, 'query_script_unchanged': True, 'declares_db_option': True,
                'database_rows_read': 0, 'model_calls': 0, 'remote_detector_seconds': time.perf_counter() - started}
    raise ValueError('Unknown operation')


if __name__ == '__main__':
    try:
        raw = sys.stdin.buffer.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('RPC request too large')
        response = {'ok': True, 'result': dispatch(json.loads(raw))}
    except Exception as error:
        response = {'ok': False, 'error_type': type(error).__name__, 'error': str(error)}
    print(json.dumps(response, ensure_ascii=False), flush=True)
    sys.exit(0 if response['ok'] else 1)
