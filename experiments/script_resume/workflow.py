"""Observed replay and history bindings for trusted, unchanged script pipelines.

The ordered script list and desired output paths come from the task. Dependency
edges and tool-result bindings come from actual reads/writes, not a hand-built
per-task DAG. No arbitrary NL claim coverage or hostile-code sandbox is claimed.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.concord_migration.transport import canonical, _strict_json

WORKER = Path(__file__).with_name('worker.py').resolve()
KEY = b'public synthetic script workflow key' * 2
SCHEMA = 'script-workflow/1'
MARKER = '[Earlier tool output archived locally. Verified current artifacts are supplied in the resume message.]'


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def observer_hashes():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [WORKER, Path(__file__).resolve()]}


def fingerprint(path, cost=None):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('symlinks are unsupported')
    if not path.exists():
        return {'exists': False}
    if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('only bounded regular files are supported')
    body = path.read_bytes()
    if cost is not None:
        cost['fingerprint_reads'] += 1
        cost['fingerprint_bytes'] += len(body)
        if cost['fingerprint_bytes'] > 128 * 1024 * 1024:
            raise ValueError('workflow fingerprint budget exceeded')
    return {'exists': True, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}


def safe_path(workspace, name):
    path = Path(name)
    if not isinstance(name, str) or path.is_absolute() or any(p in {'.', '..'} for p in path.parts):
        raise ValueError('expected a canonical workspace-relative path')
    full = Path(workspace).resolve() / path
    if full.resolve() != full or not full.resolve().is_relative_to(Path(workspace).resolve()):
        raise ValueError('symlinks and escaped paths are unsupported')
    return full


def run_script(workspace, script, approved, python):
    workspace = Path(workspace).resolve()
    launcher_cost = {'fingerprint_reads': 0, 'fingerprint_bytes': 0}
    if fingerprint(safe_path(workspace, script), launcher_cost).get('sha256') != approved:
        raise ValueError('current script is not the approved version')
    started = time.perf_counter()
    process = subprocess.run([str(python), '-I', '-S', '-B', str(WORKER), str(workspace), script, approved],
        cwd=workspace, env={'PATH': os.defpath, 'LANG': 'C.UTF-8'}, capture_output=True, text=True, timeout=20)
    if process.returncode != 0 or process.stderr:
        raise RuntimeError('observed script failed; no retry:\n' + process.stderr[-8000:])
    result = _strict_json(process.stdout)
    if result['script'] != script or result['approved_sha256'] != approved:
        raise ValueError('worker identity mismatch')
    result['elapsed_seconds'] = time.perf_counter() - started
    result['launcher_cost'] = launcher_cost
    return result


class Recorder:
    def __init__(self, workspace, scripts, history, python):
        self.workspace, self.scripts, self.python = Path(workspace).resolve(), scripts, str(python)
        self.history = copy.deepcopy(history)
        self.bindings, self.steps = {}, []
        self.approved = {name: fingerprint(safe_path(workspace, name))['sha256'] for name in scripts}

    def record(self, name, arguments, content, resources):
        identifier = 'observed_' + str(len(self.bindings) + 1)
        self.history.extend([
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': identifier, 'type': 'function',
             'function': {'name': name, 'arguments': canonical(arguments).decode()}}]},
            {'role': 'tool', 'tool_call_id': identifier, 'content': content},
        ])
        self.bindings[identifier] = {'content_sha256': digest(content), 'resources': sorted(resources)}

    def read(self, name):
        path = safe_path(self.workspace, name)
        before = fingerprint(path)
        content = path.read_text()
        if fingerprint(path) != before:
            raise ValueError('file changed while reading historical tool content')
        self.record('read_file', {'path': name}, content, [name])

    def run(self, name):
        if name != self.scripts[len(self.steps)]:
            raise ValueError('initial pipeline order changed')
        result = run_script(self.workspace, name, self.approved[name], self.python)
        self.steps.append(result)
        self.record('run_script', {'path': name}, result['stdout'], set(result['reads']) | set(result['writes']))

    def seal(self, goals):
        if len(self.steps) != len(self.scripts):
            raise ValueError('initial pipeline incomplete')
        body = {'schema': SCHEMA, 'history_sha256': digest(self.history), 'bindings': self.bindings,
                'steps': self.steps, 'approved': self.approved, 'goals': list(goals), 'python': self.python,
                'observer_sha256': observer_hashes()}
        closure(body['steps'], goals)
        return {'body': body, 'hmac_sha256': seal(body)}


def seal(body):
    return hmac.new(KEY, SCHEMA.encode() + b'\0' + canonical(body), hashlib.sha256).hexdigest()


def validate(checkpoint, history):
    if set(checkpoint) != {'body', 'hmac_sha256'} or not hmac.compare_digest(checkpoint['hmac_sha256'], seal(checkpoint['body'])):
        raise ValueError('checkpoint authentication failed')
    body = checkpoint['body']
    if body['schema'] != SCHEMA or body['history_sha256'] != digest(history):
        raise ValueError('original history changed')
    if body['observer_sha256'] != observer_hashes():
        raise ValueError('observation implementation changed; new capture is required')
    return body


def closure(steps, goals):
    writers = {}
    for index, step in enumerate(steps):
        for name in step['writes']:
            if name in writers:
                raise ValueError('multiple producers for one output are unsupported')
            writers[name] = index
    if not goals or not set(goals) <= set(writers):
        raise ValueError('goals require observed producers')
    selected, resources, visiting = set(), set(), set()

    def visit(index):
        if index in visiting:
            raise ValueError('cyclic pipeline')
        if index in selected:
            return
        visiting.add(index)
        step = steps[index]
        resources.update(step['reads'])
        resources.update(step['writes'])
        for name in step['reads']:
            if name in writers:
                parent = writers[name]
                if parent >= index:
                    raise ValueError('dependency is not an earlier producer')
                visit(parent)
        visiting.remove(index)
        selected.add(index)

    for name in goals:
        visit(writers[name])
    return sorted(selected), sorted(resources)


def repair(workspace, checkpoint, history):
    """Refresh the recorded pipeline, checking current outputs before any reuse.

    Re-execution discovers current file accesses. New producer edges or changed
    output names fail explicitly; unproduced new input files are allowed. Output
    equality can stop downstream replay, including changes filtered by cleaner.
    """
    body = validate(checkpoint, history)
    workspace = Path(workspace).resolve()
    selected, _ = closure(body['steps'], body['goals'])
    cost = {'fingerprint_reads': 0, 'fingerprint_bytes': 0, 'script_runs': 0,
            'stdlib_directory_entries': 0}
    steps, actions = copy.deepcopy(body['steps']), []
    runtime_checked, directories_checked = {}, {}
    binary_sha = fingerprint(Path(sys.executable).resolve(), cost)['sha256']
    for index in selected:
        step = steps[index]
        script = step['script']
        if fingerprint(safe_path(workspace, script), cost).get('sha256') != body['approved'][script]:
            raise ValueError('program source changed; new approval/capture is required')
        runtime = step['runtime']
        if runtime['version'] != sys.version or runtime['executable'] != str(Path(sys.executable).resolve()):
            raise ValueError('interpreter identity changed')
        if runtime['executable_sha256'] != binary_sha:
            raise ValueError('interpreter binary changed')
        for name, expected in runtime['stdlib_files'].items():
            if name not in runtime_checked:
                runtime_checked[name] = fingerprint(name, cost)
            if runtime_checked[name] != expected:
                raise ValueError('standard library dependency changed')
        for name, expected in runtime['stdlib_directories'].items():
            if name not in directories_checked:
                directories_checked[name] = sorted(os.listdir(name))
                cost['stdlib_directory_entries'] += len(directories_checked[name])
                if cost['stdlib_directory_entries'] > 10000:
                    raise ValueError('standard-library directory budget exceeded')
            if directories_checked[name] != expected:
                raise ValueError('standard-library import directory changed')
        changed_inputs = [name for name, fact in step['reads'].items() if fingerprint(safe_path(workspace, name), cost) != fact]
        changed_outputs = [name for name, fact in step['writes'].items() if fingerprint(safe_path(workspace, name), cost) != fact]
        if changed_inputs or changed_outputs:
            current = run_script(workspace, script, body['approved'][script], body['python'])
            if set(current['writes']) != set(step['writes']):
                raise ValueError('output set changed; pipeline requires new capture')
            old_parents = {i for i, other in enumerate(steps) if set(step['reads']) & set(other['writes'])}
            new_parents = {i for i, other in enumerate(steps) if set(current['reads']) & set(other['writes'])}
            if new_parents != old_parents:
                raise ValueError('producer dependencies changed; pipeline requires new capture')
            steps[index] = current
            cost['script_runs'] += 1
            actions.append({'script': script, 'action': 'execute', 'changed_inputs': changed_inputs,
                            'changed_outputs': changed_outputs, 'worker_cost': current['cost'],
                            'launcher_cost': current['launcher_cost']})
        else:
            actions.append({'script': script, 'action': 'reuse', 'changed_inputs': [], 'changed_outputs': []})
    _, resources = closure(steps, body['goals'])
    # Do not certify an input/output that drifted during another pipeline step.
    facts = {}
    for index in selected:
        for name, expected in {**steps[index]['reads'], **steps[index]['writes']}.items():
            actual = fingerprint(safe_path(workspace, name), cost)
            if actual != expected:
                raise ValueError('resource changed during pipeline validation')
            facts[name] = actual
    result = {'schema': SCHEMA, 'history_sha256': body['history_sha256'], 'goals': body['goals'],
            'verified_resources': resources, 'facts': facts, 'actions': actions, 'cost': cost,
            'steps': steps, 'model_calls': 0}
    return {**result, 'hmac_sha256': seal(result)}


def project(history, checkpoint, evidence, arm):
    body = validate(checkpoint, history)
    if arm not in {'full', 'ordinary_clear', 'evidence_clear'}:
        raise ValueError('unknown projection arm')
    content = {k: v for k, v in evidence.items() if k != 'hmac_sha256'}
    if not hmac.compare_digest(evidence['hmac_sha256'], seal(content)):
        raise ValueError('current evidence authentication failed')
    if evidence['history_sha256'] != body['history_sha256'] or evidence['goals'] != body['goals']:
        raise ValueError('evidence binding mismatch')
    messages, removed = copy.deepcopy(history), []
    for message in messages:
        if message['role'] != 'tool':
            continue
        identifier = message['tool_call_id']
        binding = body['bindings'][identifier]
        if digest(message['content']) != binding['content_sha256']:
            raise ValueError('historical tool content binding changed')
        covered = set(binding['resources']) <= set(evidence['verified_resources'])
        if arm == 'ordinary_clear' or (arm == 'evidence_clear' and covered):
            message['content'] = MARKER
            removed.append(identifier)
    return messages, removed
