"""Measured task progress and version-bound verification, independent of model text."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from ...runtime import timestamp
from ..detector import python_arguments
from ..v3.checkpoint import observe, safe_file
from .dependencies import analyze_script
from ..v3.evidence import EvidenceSession, identity
from .verification import CONTRACTS, verify
from .commands import classify_command
from .runtime import runtime_facts


class TaskSession:
    # Reuse only the bounded content-identity search, not the v3 single-stage state machine.
    locate = EvidenceSession.locate
    search_error = staticmethod(EvidenceSession.search_error)

    def __init__(self, capture, workspace, python, search_roots, verifier):
        if capture['version'] != 'environment/4':
            raise ValueError('Expected an explicit environment/4 task capture')
        if not search_roots:
            raise ValueError('An explicit nonempty search scope is required')
        if verifier not in CONTRACTS:
            raise ValueError('An explicit supported result contract is required')
        self.capture = deepcopy(capture)
        self.workspace, self.python = Path(workspace).resolve(), Path(python).absolute()
        self.search_roots, self.verifier = list(search_roots), verifier
        self.locations = {name: name for name in capture['files']}
        spec = CONTRACTS[verifier]
        if any(name not in capture['files'] for name in spec['inputs'] + [spec['output']]):
            raise ValueError('Captured task does not meet the selected contract')
        self.completed = {name: {'origin': 'observed_at_pause', 'call_id': None, 'bindings': None}
                          for name, step in capture['steps'].items() if step['observed_success']}
        self.receipt = self.before = self.verification = None
        self.pending_execution = None
        self.unknown = list(capture['unknown'])
        self.verifier_runs = self.verifier_reuses = 0
        self.prepare_seconds = 0.0

    def prepare(self):
        started = time.perf_counter()
        relevant_inputs = {path for step in self.capture['steps'].values() for path in step['inputs']}
        for name in sorted(relevant_inputs & set(self.capture['protected_files'])):
            if name in self.capture['sources']:
                continue
            wanted = self.capture['files'][name]
            if not safe_file(self.workspace, name).exists():
                self.locations[name] = self.locate(name, wanted)
                if name in self.capture['sqlite_databases']:
                    for suffix in ('-wal', '-shm', '-journal'):
                        self.locations[name + suffix] = self.locations[name] + suffix
        self.prepare_seconds = time.perf_counter() - started
        return self.refresh('resume')

    def before_tool(self, call):
        if self.receipt is None or self.receipt['validity'] != 'observed_snapshot':
            raise RuntimeError('Tool execution requires a current measured task receipt')
        self.before = deepcopy(self.receipt)
        if call['function']['name'] in ('run_command', 'write_file'):
            self.receipt['validity'] = 'invalidated'
            return {'call_id': call['id'], 'reason': 'possible_write_requires_actual_remeasurement'}
        return None

    def record_result(self, call, result):
        if call['function']['name'] != 'run_command' or not result['ok']:
            return
        argv = result.get('executed_argv')
        classification = classify_command(argv, result, self.workspace, python=self.python)
        if classification['supported']:
            return
        if not argv or argv[0] != str(self.python):
            self.unknown.append('opaque_resumed_command:' + call['id'] + ':' + classification['reason'])
            return
        args = python_arguments(argv)
        if not args or args[0].startswith('-'):
            self.unknown.append('unsupported_resumed_python_command:' + call['id'] + ':' + classification['reason'])
            return
        if {'-h', '--help'}.intersection(args):
            return
        name = str(safe_file(self.workspace, args[0]).relative_to(self.workspace))
        if name not in self.capture['steps']:
            self.unknown.append('unplanned_resumed_script:' + name)
            return
        ready = {item['stage'] for item in self.before['ready_commands']}
        source = safe_file(self.workspace, name).read_text(encoding='utf-8')
        actual = analyze_script(source, name, args[1:])
        planned = self.capture['steps'][name]
        expected_inputs = {self.locations[path] for path in planned['inputs']}
        expected_outputs = {self.locations[path] for path in planned['outputs']}
        flags = argv[1:len(argv) - len(args)]
        if (name not in ready or flags != planned.get('python_flags', [])
                or actual['unknown'] or set(actual['inputs']) != expected_inputs
                or set(actual['outputs']) != expected_outputs):
            self.unknown.append('successful_execution_outside_current_plan:' + call['id'])
            return
        inputs = set(planned['source_files']) | (set(planned['inputs']) - set(planned['outputs']))
        bindings = {self.locations[path]: self.before['files'][self.locations[path]] for path in inputs}
        self.pending_execution = {'stage': name, 'call_id': call['id'], 'inputs_before': bindings}

    def _command(self, name):
        step = self.capture['steps'][name]
        overrides = {}
        for access in step['accesses']:
            old = access['path']
            new = self.locations[old]
            if access['read'] and old != new:
                if not access['parameter']:
                    return None, 'relocated_input_has_no_supported_option:' + old
                flag = access['parameter']
                if flag in overrides and overrides[flag] != new:
                    return None, 'ambiguous_relocated_option:' + flag
                overrides[flag] = new
        # Original supported invocation arguments are preserved; changed options are replaced.
        original, argv, index = step['argv'], [], 0
        aliases = {alias: flag for flag, option in step['options'].items()
                   for alias in option.get('aliases', [flag])}
        while index < len(original):
            raw = original[index].partition('=')[0]
            flag = aliases.get(raw, raw)
            if flag in overrides:
                index += 1 if '=' in original[index] else 2
            else:
                argv.append(original[index])
                index += 1
        argv += [part for flag, path in sorted(overrides.items()) for part in (flag, path)]
        return ['python', *step.get('python_flags', []), name, *argv], None

    def refresh(self, reason):
        started = time.perf_counter()
        paths = set(self.capture['files']) | set(self.locations.values())
        current = observe(self.workspace, paths)
        blocked = []
        for name in self.capture['protected_files']:
            if current[self.locations[name]] != self.capture['files'][name]:
                blocked.append('protected_file_changed:' + name)
            if self.locations[name] != name and current[name]['exists']:
                blocked.append('relocated_file_reappeared_at_old_path:' + name)
        for name in self.capture['sources']:
            if current[name].get('sha256') != self.capture['sources'][name]:
                blocked.append('source_missing_or_changed:' + name)
        for database in self.capture['sqlite_databases']:
            for suffix in ('-wal', '-shm', '-journal'):
                logical = database + suffix
                if current[logical]['exists'] or current[self.locations[logical]]['exists']:
                    blocked.append('sqlite_sidecar_requires_review:' + self.locations[logical])
        if self.pending_execution:
            execution = self.pending_execution
            name = execution['stage']
            outputs = {self.locations[path]: current[self.locations[path]]
                       for path in self.capture['steps'][name]['outputs']}
            if any(current[path] != fact for path, fact in execution['inputs_before'].items()):
                blocked.append('inputs_changed_during_execution:' + name)
            elif not all(fact['exists'] for fact in outputs.values()):
                blocked.append('successful_stage_missing_output:' + name)
            else:
                self.completed[name] = {'origin': 'executed_after_resume', 'call_id': execution['call_id'],
                    'bindings': {**execution['inputs_before'], **outputs}}
            self.pending_execution = None
        stale = []
        for name, entry in self.completed.items():
            if entry['bindings'] and any(current[path] != fact for path, fact in entry['bindings'].items()):
                stale.append(name)
                blocked.append('completed_stage_bindings_changed:' + name)
        pending = [name for name in self.capture['order'] if name not in self.completed or name in stale]
        for name in pending:
            if name not in self.completed:
                blocked.extend('pending_output_without_observed_execution:' + path
                    for path in self.capture['steps'][name]['outputs'] if current[self.locations[path]]['exists'])
        modules = sorted({module for name in pending for module in self.capture['steps'][name]['modules']})
        runtime = runtime_facts(modules, self.python, self.workspace)
        blocked.extend('module_not_discoverable:' + name for name, fact in runtime['modules'].items()
                       if not fact['discoverable'])
        unknown = sorted(set(self.unknown))
        ready = []
        for name in pending:
            step = self.capture['steps'][name]
            if any(parent not in self.completed or parent in stale for parent in step['depends_on']):
                continue
            inputs = set(step['inputs']) - set(step['outputs'])
            missing = [path for path in inputs if not current[self.locations[path]]['exists']]
            if missing:
                blocked.extend('required_file_missing:' + path for path in missing)
                continue
            argv, error = self._command(name)
            if error:
                blocked.append(error)
            elif not blocked and not unknown:
                ready.append({'stage': name, 'argv': argv})
        blocked = sorted(set(blocked))
        if blocked or unknown:
            ready = []
        verification = None
        if not pending and not blocked and not unknown:
            # Runtime changes also revoke numeric evidence, even when tracked files match.
            signature = identity({'files': current, 'runtime': runtime, 'completed': self.completed})
            if self.verification is not None and self.verification['signature'] == signature:
                verification = self.verification['result']
                self.verifier_reuses += 1
            else:
                spec = CONTRACTS[self.verifier]
                if not current[self.locations[spec['output']]]['exists']:
                    verification = {'contract': self.verifier, 'passed': False,
                                    'differences': ['output_missing'], 'summary': None}
                else:
                    verification = verify(self.workspace, self.verifier, self.locations)
                    self.verifier_runs += 1
                if observe(self.workspace, paths) != current:
                    raise RuntimeError('Files changed during independent task verification')
                verification['protected_files_unchanged'] = True
                self.verification = {'signature': signature, 'result': verification}
        else:
            self.verification = None
        completed = [{'stage': name, 'evidence': self.completed[name]['origin']}
                     for name in self.capture['order'] if name in self.completed and name not in stale]
        remaining = ([{'kind': 'resolve_changes', 'items': blocked + unknown}] if blocked or unknown else
                     [{'kind': 'execute', 'stage': name} for name in pending] if pending else
                     [{'kind': 'report_verified_result'}] if verification and verification['passed'] else
                     [{'kind': 'resolve_verification', 'differences': verification['differences']}])
        facts = {'files': current, 'locations': self.locations, 'execution': runtime,
                 'completed_steps': completed, 'pending_steps': pending, 'ready_commands': ready,
                 'blocked': blocked, 'unknown': unknown, 'verification': verification, 'remaining': remaining}
        previous_id = self.receipt['evidence_id'] if self.receipt else None
        self.receipt = {'version': 'environment/4', **facts, 'evidence_id': identity(facts),
            'validity': 'observed_snapshot', 'checked_at': timestamp(), 'workspace': str(self.workspace),
            'reason': reason, 'seconds': time.perf_counter() - started,
            'verifier_runs': self.verifier_runs, 'verifier_reuses': self.verifier_reuses,
            'changed': previous_id is not None and previous_id != identity(facts),
            'scope': 'Bounded file and interpreter observations; no atomic snapshot or universal compatibility proof'}
        return deepcopy(self.receipt)

    def public_result(self, detail='full'):
        if detail not in ('full', 'status'):
            raise ValueError('Unknown result detail policy')
        if self.receipt is None or self.receipt['validity'] != 'observed_snapshot':
            raise RuntimeError('No current task evidence')
        receipt = self.receipt
        result = {key: deepcopy(receipt[key]) for key in ('version', 'validity', 'completed_steps',
            'pending_steps', 'ready_commands', 'blocked', 'unknown', 'verification', 'remaining')}
        result['evidence_id'] = receipt['evidence_id'][:12]
        result['relocated'] = [{'previous': old, 'current': new} for old, new in sorted(self.locations.items())
                               if old != new and receipt['files'][new]['exists']]
        if detail == 'status' and result['verification'] is not None:
            result['verification'].pop('summary', None)
        return result
