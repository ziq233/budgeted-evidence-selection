"""Create an explicit v3 sidecar; never relabel or overwrite an old checkpoint."""
import hashlib
import json
from pathlib import Path
import time

from ...environment import workspace_path
from ...runtime import timestamp
from ..detector import python_arguments
from .dependencies import analyze_script

MAX_FILES = 64
MAX_SCRIPTS = 12
MAX_BYTES = 64 * 1024 * 1024
MAX_SCOPE_BYTES = 128 * 1024 * 1024


def fingerprint(path):
    """Fail if the file changes during hashing; do not silently hash it again."""
    if path.is_symlink():
        raise ValueError('Symbolic link is outside v3 file evidence coverage: ' + str(path))
    if not path.exists():
        return {'exists': False}
    if not path.is_file():
        raise ValueError('Expected a regular file: ' + str(path))
    before = path.stat()
    if before.st_size > MAX_BYTES:
        raise ValueError('File exceeds the v3 evidence size bound: ' + str(path))
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError('File changed during observation: ' + str(path))
    return {'exists': True, 'bytes': after.st_size, 'sha256': digest.hexdigest()}


def safe_file(workspace, relative):
    # workspace_path resolves links; reject them first so provenance stays explicit.
    root = workspace.resolve()
    workspace_path(root, relative)
    target = root
    for part in Path(relative).parts:
        target = target / part
        if target.is_symlink():
            raise ValueError('Symbolic link in evidence path: ' + relative)
    return target


def observe(workspace, paths):
    names = sorted(set(paths))
    if len(names) > MAX_FILES:
        raise ValueError('v3 evidence scope exceeds 64 files')
    result, size = {}, 0
    for name in names:
        path = safe_file(workspace, name)
        if path.is_file():
            size += path.stat().st_size
            if size > MAX_SCOPE_BYTES:
                raise ValueError('v3 evidence scope exceeds 128 MiB')
        result[name] = fingerprint(path)
    return result


def history_digest(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def build_checkpoint(state, workspace, next_script=None):
    if state['status'] != 'paused':
        raise ValueError('v3 capture requires an explicitly paused checkpoint')
    started = time.perf_counter()
    pending, observations_at_tools = {}, []
    for message in state['messages']:
        if message['role'] == 'assistant':
            if pending:
                raise ValueError('Historical assistant turn has unanswered tool calls')
            for call in message.get('tool_calls') or []:
                if call['id'] in pending:
                    raise ValueError('Duplicate tool call ID in one historical turn')
                pending[call['id']] = call
        if message['role'] == 'tool':
            call_id = message['tool_call_id']
            if call_id not in pending:
                raise ValueError('Historical tool result has no pending call')
            observations_at_tools.append((pending.pop(call_id), json.loads(message['content'])))
            if len(observations_at_tools) > 512:
                raise ValueError('History exceeds the 512-call analysis bound')
    if pending:
        raise ValueError('Historical tools must be paired and within the 512-call bound')
    scripts, executions, observations = set(), {}, []
    for history_index, (call, result) in enumerate(observations_at_tools):
        call_id, function = call['id'], call['function']
        args = json.loads(function['arguments'])
        if function['name'] == 'read_file' and result['ok'] and args['path'].endswith('.py'):
            scripts.add(str(safe_file(workspace, args['path']).resolve().relative_to(workspace.resolve())))
        if function['name'] == 'run_command':
            py_args = python_arguments(args['argv'])
            if py_args and not py_args[0].startswith('-') and py_args[0].endswith('.py'):
                name = str(safe_file(workspace, py_args[0]).resolve().relative_to(workspace.resolve()))
                scripts.add(name)
                executions.setdefault(name, []).append({'call_id': call_id, 'history_index': history_index,
                                                       'argv': args['argv'], 'ok': result['ok']})
            elif py_args is not None:
                observations.append('opaque_python_history:' + call_id)
    if not scripts or len(scripts) > MAX_SCRIPTS:
        raise ValueError('Need 1–12 observed Python scripts; explicit task scope is required otherwise')
    steps = {}
    for name in sorted(scripts):
        path = safe_file(workspace, name)
        if path.stat().st_size > 200_000:
            raise ValueError('Script exceeds analysis bound: ' + name)
        source = path.read_bytes().decode('utf-8')
        invocations = executions.get(name, [])
        productive = [entry for entry in invocations if entry['ok']
                      and not {'--help', '-h'}.intersection(entry['argv'])]
        argv = python_arguments(productive[-1]['argv'])[1:] if productive else []
        info = analyze_script(source, name, argv)
        info.update(observed_success=bool(productive), invocations=invocations,
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
        steps[name] = info
    paths = set(scripts)
    for step in steps.values():
        paths.update(step['inputs'])
        paths.update(step['outputs'])
    databases = sorted({access['path'] for step in steps.values() for access in step['accesses'] if access['kind'] == 'sqlite'})
    sidecars = {database + suffix for database in databases for suffix in ('-wal', '-shm', '-journal')}
    paths.update(sidecars)
    facts = observe(workspace, paths)
    if any(facts[name]['exists'] for name in sidecars):
        raise ValueError('SQLite sidecars are outside this capture format; require a checkpointed single-file database')
    for name, step in steps.items():
        if step['source_sha256'] != facts[name]['sha256']:
            raise RuntimeError('Script changed during pause capture: ' + name)
    produced = {path for step in steps.values() if step['observed_success']
                for path in step['outputs'] if facts[path]['exists']}
    candidates = [name for name, step in steps.items() if not step['observed_success']
                  and set(step['inputs']) & produced and step['outputs']
                  and any(not facts[path]['exists'] for path in step['outputs'])]
    if next_script is None:
        if len(candidates) != 1:
            raise ValueError('Next step is not uniquely inferable; explicitly provide next_script: ' + repr(candidates))
        next_script = candidates[0]
    else:
        next_script = str(safe_file(workspace, next_script).resolve().relative_to(workspace.resolve()))
    if next_script not in steps or steps[next_script]['observed_success']:
        raise ValueError('Selected next step must be an observed, not-yet-successful script')
    if not steps[next_script]['outputs'] or any(facts[name]['exists'] for name in steps[next_script]['outputs']):
        raise ValueError('Selected next step must have identified, not-yet-existing outputs')
    inputs = set(steps[next_script]['inputs']) - set(steps[next_script]['outputs'])
    if any(not facts[name]['exists'] for name in inputs):
        raise ValueError('Pause point is missing a required next-step input')
    # Capture identities only. An old history cannot retroactively prove producer provenance.
    protected = sorted(name for name, fact in facts.items() if fact['exists'])
    return {'version': 'environment/3', 'captured_at': timestamp(), 'captured_workspace': str(workspace.resolve()),
            'history_sha256': history_digest(state['messages']), 'model': state['model'],
            'steps': steps, 'next_script': next_script, 'files': facts, 'protected_files': protected,
            'sqlite_databases': databases,
            'completed_observations': [name for name, step in steps.items() if step['observed_success']],
            'unknown': sorted(set(observations)), 'capture_seconds': time.perf_counter() - started,
            'provenance': 'Observed command success and file bytes at pause; producer-time inputs are not proven',
            'coverage': 'Only observed scripts and bounded static candidates; no future-task discovery'}
