"""Fresh, scoped measurements and explicit invalidation; no tool-result forgery."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

from ...runtime import timestamp
from ..detector import detect, python_arguments
from .checkpoint import fingerprint, observe, safe_file, MAX_BYTES, MAX_SCOPE_BYTES
from .dependencies import analyze_script
from .verification import verify_log_summary


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class EvidenceSession:
    def __init__(self, checkpoint, workspace, python, search_roots=('.',), verifier=None):
        if checkpoint['version'] != 'environment/3':
            raise ValueError('Expected an explicit environment/3 capture')
        if verifier not in (None, 'log-summary-v1'):
            raise ValueError('Unknown verifier contract')
        if not search_roots:
            raise ValueError('Explicit, nonempty search scope is required')
        self.checkpoint = deepcopy(checkpoint)
        self.workspace, self.python = Path(workspace).resolve(), Path(python).absolute()
        self.search_roots, self.verifier = list(search_roots), verifier
        self.locations = {name: name for name in checkpoint['files']}
        self.receipt = None
        self.verification = None
        self.executed_next_step = False
        self.invalidation = []
        self.prepare_seconds = 0.0
        self.next_script = checkpoint['next_script']
        if verifier:
            # Semantic schema is explicitly selected by the caller, never inferred from a filename.
            step = checkpoint['steps'][self.next_script]
            if step['outputs'] != ['incident_summary.json'] or 'requests.jsonl' not in checkpoint['protected_files']:
                raise ValueError('Selected task does not meet the log-summary-v1 contract')

    def locate(self, original, wanted):
        """Search bounded authorized roots by size/hash only; no database reads."""
        matches, visited, byte_count, item_count = [], set(), 0, 0
        for root_name in self.search_roots:
            root = safe_file(self.workspace, root_name)
            if not root.is_dir():
                raise ValueError('Search root must be an existing workspace directory: ' + root_name)
            for directory, dirs, files in os.walk(root, followlinks=False, onerror=self.search_error):
                dirs.sort()
                for name in sorted(dirs + files):
                    path = Path(directory) / name
                    if path in visited:
                        continue
                    visited.add(path)
                    item_count += 1
                    if item_count > 2048:
                        raise ValueError('Identity search exceeds 2048 entries; narrow search_roots')
                    if path.is_symlink():
                        raise ValueError('Identity search encountered a symbolic link: ' + str(path))
                    if not path.is_file() or path.suffix != Path(original).suffix:
                        continue
                    size = path.stat().st_size
                    if size != wanted['bytes']:
                        continue
                    byte_count += size
                    if size > MAX_BYTES or byte_count > MAX_SCOPE_BYTES:
                        raise ValueError('Identity search exceeds its hash byte budget')
                    if fingerprint(path) == wanted:
                        matches.append(str(path.relative_to(self.workspace)))
        if len(matches) != 1:
            raise ValueError(f'Expected one content-identical candidate for {original}; found {len(matches)}')
        return matches[0]

    @staticmethod
    def search_error(error):
        raise error

    def prepare(self):
        started = time.perf_counter()
        step = self.checkpoint['steps'][self.next_script]
        produced = {name for info in self.checkpoint['steps'].values() if info['observed_success'] for name in info['outputs']}
        for name in set(step['inputs']) & produced:
            wanted = self.checkpoint['files'][name]
            current = fingerprint(safe_file(self.workspace, name))
            if wanted['exists'] and not current['exists']:
                self.locations[name] = self.locate(name, wanted)
                if name in self.checkpoint['sqlite_databases']:
                    for suffix in ('-wal', '-shm', '-journal'):
                        self.locations[name + suffix] = self.locations[name] + suffix
        self.prepare_seconds = time.perf_counter() - started
        return self.refresh('resume')

    def before_tool(self, call):
        function = call['function']
        args = json.loads(function['arguments'])
        reason = None
        if function['name'] == 'write_file':
            reason = {'kind': 'write_attempt', 'path': args.get('path'), 'call_id': call['id']}
        elif function['name'] == 'run_command':
            # Even ls is not intercepted or substituted. Unknown process effects revoke the receipt.
            reason = {'kind': 'command_effects_not_assumed', 'call_id': call['id']}
        if reason:
            if self.receipt:
                self.receipt['validity'] = 'invalidated'
            self.invalidation.append(reason)
        return reason

    def record_result(self, call, result):
        if call['function']['name'] != 'run_command' or not result['ok']:
            return
        argv = result.get('executed_argv')
        if not argv:
            return
        args = python_arguments(argv)
        if (argv[0] == str(self.python) and args and not args[0].startswith('-')
                and safe_file(self.workspace, args[0]).resolve() == safe_file(self.workspace, self.next_script).resolve()
                and not {'-h', '--help'}.intersection(args)):
            self.executed_next_step = True

    def refresh(self, reason):
        started = time.perf_counter()
        wanted = self.checkpoint['files']
        paths = sorted(set(self.locations.values()) | set(wanted))
        # Recheck actual bytes, including after read-only tools, to notice external changes.
        current = observe(self.workspace, paths)
        protected_changes = [name for name in self.checkpoint['protected_files']
                             if current[self.locations[name]] != wanted[name]]
        for old, new in self.locations.items():
            if old != new and current[old]['exists']:
                protected_changes.append(old)
        script_current = current[self.next_script]
        if not script_current['exists']:
            raise FileNotFoundError('Next script is missing: ' + self.next_script)
        if script_current['bytes'] > 200_000:
            raise ValueError('Next script exceeds the analysis size bound')
        source = safe_file(self.workspace, self.next_script).read_bytes().decode('utf-8')
        if hashlib.sha256(source.encode()).hexdigest() != script_current['sha256']:
            raise RuntimeError('Script changed while reading it for dependency analysis')
        step = analyze_script(source, self.next_script)
        overrides, blocked = {}, []
        for access in step['accesses']:
            if not access['read']:
                continue
            old = access['path']
            new = self.locations.get(old, old)
            if new != old:
                if not access['parameter']:
                    blocked.append('relocated_input_has_no_supported_option:' + old)
                elif access['parameter'] in overrides and overrides[access['parameter']] != new:
                    blocked.append('ambiguous_option_mapping:' + access['parameter'])
                else:
                    overrides[access['parameter']] = new
        argv = [part for flag, path in sorted(overrides.items()) for part in (flag, path)]
        resolved = analyze_script(source, self.next_script, argv)
        unknown = sorted(set(self.checkpoint['unknown']) | set(resolved['unknown']))
        blocked.extend('protected_file_changed:' + name for name in sorted(set(protected_changes)))
        for database in self.checkpoint['sqlite_databases']:
            for suffix in ('-wal', '-shm', '-journal'):
                logical = database + suffix
                if current[logical]['exists'] or current[self.locations[logical]]['exists']:
                    blocked.append('sqlite_sidecar_requires_review:' + self.locations[logical])
        required = sorted(set(resolved['inputs']) - set(resolved['outputs']))
        extra = set(required) - set(current)
        if extra:
            # A newly introduced dependency is measured but is not mistaken for an old verified one.
            current = observe(self.workspace, paths + sorted(extra))
        blocked.extend('required_file_missing:' + name for name in required if not current[name]['exists'])
        probe = detect({'files': [], 'modules': resolved['modules'], 'commands': []}, self.python, self.workspace)
        runtime = probe['facts']
        execution_checks = ['module_not_discoverable:' + name for name, fact in runtime['modules'].items() if not fact['discoverable']]
        if not self.executed_next_step:
            blocked.extend(execution_checks)
        initial_id = self.receipt['evidence_id'] if self.receipt else None
        unchanged = [self.locations[name] for name in self.checkpoint['protected_files']
                     if current[self.locations[name]] == wanted[name]]
        facts = {'files': current, 'locations': self.locations, 'execution': runtime,
                 'content_unchanged': sorted(unchanged), 'execution_checks': execution_checks,
                 'unknown': unknown, 'blocked': sorted(set(blocked))}
        evidence_id = identity(facts)
        previous_checks = self.verification
        if self.verifier and self.executed_next_step:
            verification_files = {name: current[name] for name in sorted(current)}
            signature = identity(verification_files)
            if previous_checks is None or previous_checks['signature'] != signature:
                output = 'incident_summary.json'
                if not current.get(output, {}).get('exists'):
                    result = {'contract': self.verifier, 'passed': False, 'differences': ['output_missing']}
                else:
                    result = verify_log_summary(self.workspace, self.locations['requests.jsonl'], output)
                # Hash again around verification to detect races; no automatic retry.
                after = observe(self.workspace, current)
                if after != current:
                    raise RuntimeError('Files changed while verifying the task result')
                result['protected_files_unchanged'] = not protected_changes
                result['passed'] = result['passed'] and not protected_changes
                self.verification = {'signature': signature, 'result': result, 'checked_at': timestamp()}
        elif self.verification:
            raise RuntimeError('Verification exists without an observed successful task execution')
        self.receipt = {'version': 'environment/3', 'evidence_id': evidence_id,
                        'previous_evidence_id': initial_id, 'checked_at': timestamp(),
                        'workspace': str(self.workspace), 'validity': 'observed_snapshot',
                        **facts, 'next_script': self.next_script,
                        'next_argv': ['python', self.next_script, *argv] if not blocked and not unknown and not self.executed_next_step else None,
                        'next_step_executed': self.executed_next_step,
                        'verification': self.verification['result'] if self.verification else None,
                        'verification_contract': self.verifier,
                        'verification_required': self.verification is None or not self.verification['result']['passed'],
                        'reason': reason, 'invalidations': list(self.invalidation),
                        'changed_since_previous': initial_id is not None and evidence_id != initial_id,
                        'seconds': time.perf_counter() - started,
                        'scope': 'Scoped point-in-time file/runtime observations; no atomic snapshot or universal compatibility proof',
                        'detector_database_rows_read': 0}
        self.invalidation.clear()
        return deepcopy(self.receipt)

    def compact_result(self):
        if not self.receipt or self.receipt['validity'] != 'observed_snapshot':
            raise RuntimeError('No current measured receipt')
        return {'evidence_id': self.receipt['evidence_id'][:12],
                'validity': self.receipt['validity'],
                'changed': self.receipt['changed_since_previous'],
                'next_step_executed': self.receipt['next_step_executed'],
                'blocked': self.receipt['blocked'],
                'verification': self.receipt['verification'],
                'verification_required': self.receipt['verification_required']}
