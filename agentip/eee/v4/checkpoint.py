"""Capture observed stages and their file graph; no retroactive provenance claim."""
import hashlib
import json
from pathlib import Path
import time

from ...runtime import timestamp
from ..detector import python_arguments
from ..v3.checkpoint import history_digest, observe, safe_file, MAX_SCRIPTS
from .dependencies import analyze_script
from .commands import classify_command
from .inline import analyze_inspection


def _history(messages):
    pending, records = {}, []
    for message in messages:
        if message['role'] == 'assistant':
            if pending:
                raise ValueError('Unanswered historical tool calls')
            for call in message.get('tool_calls') or []:
                if call['id'] in pending:
                    raise ValueError('Duplicate historical call ID in a turn')
                pending[call['id']] = call
        elif message['role'] == 'tool':
            if message['tool_call_id'] not in pending:
                raise ValueError('Historical tool result has no paired call')
            records.append((pending.pop(message['tool_call_id']), json.loads(message['content'])))
            if len(records) > 512:
                raise ValueError('Task capture exceeds 512 historical calls')
    if pending:
        raise ValueError('Unanswered historical tool calls')
    return records


def _source(workspace, name):
    path = safe_file(workspace, name)
    if path.stat().st_size > 200_000:
        raise ValueError('Script exceeds the 200 KB analysis bound: ' + name)
    return path.read_bytes().decode('utf-8')


def capture_task(state, workspace):
    if state['status'] != 'paused':
        raise ValueError('Task capture requires an explicitly paused session')
    workspace = Path(workspace).resolve()
    started = time.perf_counter()
    scripts, invocations, unknown, observations, unknown_details = set(), {}, [], [], []
    for index, (call, result) in enumerate(_history(state['messages'])):
        function = call['function']
        arguments = json.loads(function['arguments'])
        if function['name'] == 'read_file' and result['ok']:
            name = str(safe_file(workspace, arguments['path']).relative_to(workspace))
            observations.append({'call_id': call['id'], 'kind': 'native_file_read', 'files': [name],
                'historical_result_ok': True, 'reusable_after_resume': False})
            if name.endswith('.py'):
                scripts.add(name)
        elif function['name'] == 'run_command':
            args = python_arguments(arguments['argv'])
            classification = classify_command(arguments['argv'], result, workspace,
                python=state['segments'][-1]['python'])
            if classification['supported']:
                observation = classification['observation']
                observations.append({'call_id': call['id'], **observation})
                if observation.get('full_content'):
                    scripts.update(path for path in observation['files'] if path.endswith('.py'))
            elif args and not args[0].startswith('-') and args[0].endswith('.py'):
                name = str(safe_file(workspace, args[0]).relative_to(workspace))
                scripts.add(name)
                actual = result.get('executed_argv')
                if not actual or actual[0] != state['segments'][-1]['python'] or actual[1:] != arguments['argv'][1:]:
                    unknown.append('historical_script_execution_binding_mismatch:' + call['id'])
                flags = arguments['argv'][1:len(arguments['argv']) - len(args)]
                invocations.setdefault(name, []).append({'call_id': call['id'], 'history_index': index,
                    'argv': args[1:], 'python_flags': flags, 'ok': result['ok']})
            else:
                issue = 'opaque_historical_command:' + call['id']
                unknown.append(issue)
                unknown_details.append({'issue': issue, 'call_id': call['id'],
                    'requested_argv': arguments['argv'], 'executed_argv': result.get('executed_argv'),
                    'ok': result['ok'], 'reason': classification['reason']})
    if not scripts or len(scripts) > MAX_SCRIPTS:
        raise ValueError('Task capture requires 1–12 observed scripts')
    steps, sources = {}, {}
    for name in sorted(scripts):
        source = _source(workspace, name)
        sources[name] = hashlib.sha256(source.encode()).hexdigest()
        inspection = analyze_inspection(source, workspace)
        if inspection['supported'] and not invocations.get(name):
            observations.append({'kind': 'observed_inspection_source', 'script': name,
                'reusable_after_resume': False, **inspection})
            continue
        entries = [entry for entry in invocations.get(name, [])
                   if not {'-h', '--help'}.intersection(entry['argv'])]
        argv = entries[-1]['argv'] if entries else []
        info = analyze_script(source, name, argv)
        if not info['outputs']:
            unknown.append('stage_has_no_identified_outputs:' + name)
        if len({json.dumps([entry['argv'], entry.get('python_flags', [])]) for entry in entries}) > 1:
            unknown.append('multiple_invocation_arguments_require_explicit_stages:' + name)
        info.update(id=name, argv=argv, source_files=[name], observed_success=any(e['ok'] for e in entries),
                    python_flags=entries[-1].get('python_flags', []) if entries else [], invocations=entries)
        steps[name] = info
    # Protect local import files, including their import closure. Their effects remain unknown.
    pending = [(name, module) for name, step in steps.items() for module in step['modules']]
    seen = set()
    while pending:
        owner, module = pending.pop()
        if (owner, module) in seen:
            continue
        seen.add((owner, module))
        candidates = [path for path in (module + '.py', module + '/__init__.py')
                      if safe_file(workspace, path).is_file()]
        if len(candidates) > 1:
            raise ValueError('Ambiguous local module: ' + module)
        if not candidates:
            continue
        local = candidates[0]
        if local not in sources:
            if len(sources) >= MAX_SCRIPTS:
                raise ValueError('Local source closure exceeds 12 files')
            source = _source(workspace, local)
            sources[local] = hashlib.sha256(source.encode()).hexdigest()
        else:
            source = _source(workspace, local)
        steps[owner]['source_files'].append(local)
        steps[owner]['unknown'].append('local_import_effects_not_resolved:' + local)
        helper = analyze_script(source, local)
        pending.extend((owner, child) for child in helper['modules'])
    paths = set(sources)
    paths.update(path for item in observations for path in item.get('files', []))
    producers = {}
    for name, step in steps.items():
        step['source_files'] = sorted(set(step['source_files']))
        paths.update(step['inputs'])
        paths.update(step['outputs'])
        for output in step['outputs']:
            if output in producers:
                raise ValueError('Multiple observed producers for file: ' + output)
            producers[output] = name
    for name, step in steps.items():
        step['depends_on'] = sorted({producers[path] for path in step['inputs']
                                    if path in producers and producers[path] != name})
        unknown.extend(name + ':' + item for item in step['unknown'])
    visiting, visited, order = set(), set(), []

    def visit(name):
        if name in visiting:
            raise ValueError('Cycle in observed task graph: ' + name)
        if name in visited:
            return
        visiting.add(name)
        for parent in steps[name]['depends_on']:
            visit(parent)
        visiting.remove(name)
        visited.add(name)
        order.append(name)

    for name in sorted(steps):
        visit(name)
    databases = sorted({entry['path'] for step in steps.values()
                        for entry in step['accesses'] if entry['kind'] == 'sqlite'})
    sidecars = {name + suffix for name in databases for suffix in ('-wal', '-shm', '-journal')}
    facts = observe(workspace, paths | sidecars)
    if any(facts[name]['exists'] for name in sidecars):
        raise ValueError('SQLite sidecars require an explicit database snapshot')
    for name, digest in sources.items():
        if facts[name]['sha256'] != digest:
            raise RuntimeError('Source changed while capturing task: ' + name)
    for name, step in steps.items():
        if step['observed_success'] and any(not facts[path]['exists'] for path in step['outputs']):
            raise ValueError('Successful stage has a missing declared output: ' + name)
        for path in set(step['inputs']) - set(step['outputs']):
            if not facts[path]['exists'] and path not in producers:
                raise ValueError('Required input has neither a file nor an observed producer: ' + path)
        if not step['observed_success'] and any(facts[path]['exists'] for path in step['outputs']):
            raise ValueError('Pending stage has an unexplained existing output: ' + name)
    if all(step['observed_success'] for step in steps.values()):
        raise ValueError('Task capture has no pending observed stage')
    return {'version': 'environment/4', 'captured_at': timestamp(), 'captured_workspace': str(workspace),
        'history_sha256': history_digest(state['messages']), 'model': state['model'],
        'steps': steps, 'order': order, 'files': facts, 'sources': sources,
        'protected_files': sorted(name for name, fact in facts.items() if fact['exists']),
        'sqlite_databases': databases, 'unknown': sorted(set(unknown)),
        'historical_observations': observations,
        'unknown_details': unknown_details,
        'capture_seconds': time.perf_counter() - started,
        'provenance': 'Successful historical commands and pause-time bytes; producer-time provenance is unproven',
        'coverage': 'Observed scripts, bounded static file candidates and local-source identities; no future-task discovery'}
