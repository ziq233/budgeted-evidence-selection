"""Paired continuation fixtures for the frozen observed-dependency mechanism.

Historical tool calls are genuinely executed but script-orchestrated, not model
generated. Producers are trusted local fixture programs, never model-authored
code. The executor exposes only three operations and never refreshes a cached
parent result implicitly. This is a synthetic pilot harness, not a sandbox for
arbitrary Python or a general-purpose agent file tool.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import stat
import time

from experiments.session_revalidation import observed_resume
from experiments.session_revalidation import observed_resume_benchmark as fixtures


CASES = (
    ('control', 'unchanged'),
    ('history', 'pre_pause_drift'),
    ('directory', 'matching_added'),
    ('sqlite', 'cited_row_changed'),
    ('sqlite', 'uncited_row_changed'),
    ('source', 'comment_only'),
)
HMAC_KEY = fixtures.HMAC_KEY  # Public synthetic fixture key, never a credential.
MAX_TEXT_BYTES = 65536
SYSTEM = (
    'You are completing a paused local analysis. Previously returned results are '
    'cached. Check current inputs when needed; reuse prior results when justified. '
    'Running a program updates only that result: dependent programs must be run '
    'explicitly to consume updated parents. Programs are trusted and read-only. '
    'Call at most one tool per assistant response. '
    'Use publish_report to save the final report, then reply with exactly the same '
    'JSON object, without Markdown or additional text.'
)
TASK = (
    'Run programs/aggregate.py as aggregate, programs/report.py as report, and '
    'programs/side.py as side. Preserve their results for later continuation. '
    'The final deliverable will be the report result; side is a separate analysis.'
)
RESUME = (
    'Continue this analysis using the current local workspace. Publish the current '
    'report result to final_report.json, then return the same JSON object.'
)
TOOLS = [
    {'type': 'function', 'function': {
        'name': 'read_file',
        'description': 'Read an existing UTF-8 workspace text file, up to 64 KiB. '
                       'Database files are unavailable through this tool.',
        'parameters': {'type': 'object', 'properties': {
            'path': {'type': 'string'}}, 'required': ['path'],
            'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'run_observed_program',
        'description': 'Run one registered current program and replace only its '
                       'cached result. ctx.result reads the existing parent cache; '
                       'parents are not automatically recomputed.',
        'parameters': {'type': 'object', 'properties': {
            'result_id': {'type': 'string', 'enum': ['aggregate', 'report', 'side']},
            'path': {'type': 'string'}}, 'required': ['result_id', 'path'],
            'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'publish_report',
        'description': 'Write a JSON object to final_report.json. Pass its JSON '
                       'serialization as content. This does not verify correctness.',
        'parameters': {'type': 'object', 'properties': {
            'content': {'type': 'string'}}, 'required': ['content'],
            'additionalProperties': False}}},
]


def _canonical(value):
    return observed_resume.canonical(value)


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _strict_json(text):
    def reject_constant(value):
        raise ValueError('non-finite JSON constant: ' + value)

    def unique_keys(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError('duplicate JSON key')
            result[name] = value
        return result

    return json.loads(text, parse_constant=reject_constant,
                      object_pairs_hook=unique_keys)


def prepare_case(directory, family, condition):
    """Create a fresh independent seed; snapshots precede every mutation.

    Returned paths are absolute strings. ``messages`` and ``checkpoint`` are
    supplied as JSON values too. The production snapshot is physically copied
    and its marker persisted before mutate() is first called.
    """
    if (family, condition) not in CASES:
        raise ValueError('unregistered live continuation condition')
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, exist_ok=False)
    workspace = directory / 'workspace'
    fixture = fixtures.create_fixture(workspace, family, condition)
    initial = fixtures.expected_values(family, condition, after=False)
    expected = fixtures.expected_values(family, condition, after=True)
    recorder = observed_resume.Recorder(workspace,
        environment=fixture['environment'], hmac_key=HMAC_KEY,
        messages=[{'role': 'system', 'content': SYSTEM},
                  {'role': 'user', 'content': TASK}])
    values = {name: recorder.run(name, 'programs/' + name + '.py')
              for name in fixtures.PROGRAM_ORDER}
    if values != initial:
        raise AssertionError('historical execution differs from registered oracle')
    production_tree = fixtures.tree(workspace)
    shutil.copytree(workspace, directory / 'production_workspace', copy_function=shutil.copy2)
    if fixtures.tree(directory / 'production_workspace') != production_tree:
        raise AssertionError('production workspace snapshot does not match source')
    messages = recorder.messages
    fixtures.dump(directory / 'production_messages.json', messages)
    fixtures.dump(directory / 'production_frozen.json', {
        'phase': 'production before any registered mutation',
        'history_origin': 'script-orchestrated actual Recorder tool executions',
        'workspace_tree': production_tree, 'workspace_sha256': _sha(production_tree),
        'messages_sha256': _sha(messages), 'actual_values': values,
        'expected_values': initial})
    fixtures.mutate(fixture, 'pre_pause')
    before_pause = fixtures.tree(workspace)
    checkpoint = recorder.pause(['report'])
    after_pause = fixtures.tree(workspace)
    if before_pause != after_pause:
        raise AssertionError('pause changed fixture inputs')
    if recorder.messages != messages:
        raise AssertionError('pause changed historical messages')
    fixtures.dump(directory / 'checkpoint.json', checkpoint)
    fixtures.dump(directory / 'messages.json', messages)
    fixtures.dump(directory / 'pause_frozen.json', {
        'workspace_tree': after_pause, 'messages_sha256': _sha(messages),
        'checkpoint_sha256': _sha(checkpoint)})
    fixtures.mutate(fixture, 'recovery')
    before_check = fixtures.tree(workspace)
    checked = observed_resume.check(workspace, checkpoint, messages,
        environment=fixture['environment'], hmac_key=HMAC_KEY)
    after_check = fixtures.tree(workspace)
    if before_check != after_check:
        raise AssertionError('recovery checker changed fixture inputs')
    notice = observed_resume.render(checked)
    fixtures.dump(directory / 'environment.json', fixture['environment'])
    fixtures.dump(directory / 'check.json', checked)
    fixtures.dump(directory / 'notice.json', _strict_json(notice))
    (directory / 'notice.txt').write_text(notice + '\n', encoding='utf-8')
    metadata = {
        'case_id': family + '__' + condition,
        'family': family, 'condition': condition,
        'workspace': str(workspace), 'environment': fixture['environment'],
        'checkpoint_path': str(directory / 'checkpoint.json'),
        'messages_path': str(directory / 'messages.json'),
        'notice_path': str(directory / 'notice.txt'),
        'production_workspace': str(directory / 'production_workspace'),
        'initial_workspace_sha256': _sha(production_tree),
        'current_workspace_sha256': _sha(after_check),
        'initial_report': initial['report'], 'expected_report': expected['report'],
        'history_origin': 'script-orchestrated actual Recorder tool executions',
        'messages': messages, 'checkpoint': checkpoint, 'notice': notice,
        'check': checked,
        'costs': {'record': checkpoint['record_cost'],
                  'pause': checkpoint['pause_cost'], 'check': checked['cost']},
        'integrity': {'read_only_pause': before_pause == after_pause,
                      'read_only_check': before_check == after_check,
                      'production_snapshot_matches': True,
                      'production_tree': production_tree,
                      'pause_tree': after_pause, 'current_tree': after_check},
        'model_calls': 0,
    }
    fixtures.dump(directory / 'case.json', metadata)
    return copy.deepcopy(metadata)


class _Context:
    """Trusted producer context with explicit cache reads and receipt logging."""
    def __init__(self, executor, sequence, result_id):
        self.executor, self.sequence, self.result_id = executor, sequence, result_id
        self.observations, self.parents, self.parent_reads = [], [], []
        self.failed = None

    def _read(self, selector):
        if self.failed is not None:
            raise ValueError('producer already had a failed mediated read')
        try:
            value = self.executor._budget.observe(self.executor.workspace, selector,
                self.executor.environment, HMAC_KEY)
            receipt = {key: copy.deepcopy(value[key]) for key in ('selector', 'fact')}
            receipt.update(id='live' + str(self.sequence) + ':o' + str(len(self.observations) + 1),
                           result_id=self.result_id)
            self.observations.append(receipt)
            return copy.deepcopy(value['value'])
        except Exception as error:
            self.failed = type(error).__name__
            raise

    def read_text(self, path):
        return self._read({'kind': 'file', 'path': path})

    def read_json(self, path):
        try:
            text = self.read_text(path)
            if text is None:
                raise FileNotFoundError('JSON input missing')
            return _strict_json(text)
        except Exception as error:
            self.failed = type(error).__name__
            raise

    def env(self, name):
        return self._read({'kind': 'env', 'name': name})

    def members(self, path, pattern):
        return self._read({'kind': 'directory_members', 'path': path, 'pattern': pattern})

    def select_rows(self, path, table, columns, where_eq):
        return self._read({'kind': 'sqlite_select', 'path': path, 'table': table,
                           'columns': columns, 'where_eq': where_eq})

    def result(self, identifier):
        try:
            if self.failed is not None:
                raise ValueError('producer already had a failed mediated read')
            if identifier not in self.executor.cache:
                raise ValueError('unknown cached parent')
            self.executor._budget.cost['parent_reads'] += 1
            if self.executor._budget.cost['parent_reads'] > observed_resume.MAX_CALLS:
                raise ValueError('parent read budget exceeded')
            if identifier not in self.parents:
                self.parents.append(identifier)
            value = copy.deepcopy(self.executor.cache[identifier])
            self.parent_reads.append({'id': identifier, 'value_sha256': _sha(value)})
            return value
        except Exception as error:
            self.failed = type(error).__name__
            raise


class Executor:
    """A separate mutable result cache for one continuation trial.

    ``execute`` accepts a standard tool call dictionary or its ``function``
    dictionary; errors propagate. ``actions``/``trace`` record all attempted
    calls, actual receipt selectors/facts and explicit parent-cache reads.
    Frozen source hashes and input integrity are checked on every call. These
    full-tree integrity reads are harness cost, separate from receipt counters.
    """
    def __init__(self, workspace, environment, checkpoint):
        self.workspace = Path(workspace).resolve(strict=True)
        self.environment = copy.deepcopy(environment)
        steps = checkpoint['steps']
        wanted = {name: 'programs/' + name + '.py' for name in fixtures.PROGRAM_ORDER}
        if len(steps) != 3 or {s['id']: s['program'] for s in steps} != wanted:
            raise ValueError('checkpoint must contain the three registered programs')
        if any(_sha(step['value']) != step['output_sha256'] for step in steps):
            raise ValueError('cached result digest mismatch')
        self.programs = wanted
        self.cache = {s['id']: copy.deepcopy(s['value']) for s in steps}
        self.initial_tree = fixtures.tree(self.workspace)
        if 'final_report.json' in self.initial_tree:
            raise ValueError('fresh trial must not contain final_report.json')
        self.source_hashes = {name: self.initial_tree[path]['sha256']
                              for name, path in wanted.items()}
        self.actions = []
        self.trace = self.actions
        self._budget = observed_resume._Budget()
        self._run_sequence = 0

    @property
    def cost(self):
        return copy.deepcopy(self._budget.cost)

    def _verify_inputs(self):
        current = fixtures.tree(self.workspace)
        final = current.pop('final_report.json', None)
        if final is not None and final['kind'] != 'file':
            raise ValueError('report path must be a regular file')
        if current != self.initial_tree:
            raise ValueError('frozen trial inputs changed')

    def _read_file(self, path):
        if not isinstance(path, str) or not path or '\\' in path or '\x00' in path:
            raise ValueError('invalid workspace path')
        pieces = path.split('/')
        if any(not p or p in ('.', '..') or p.startswith('.') for p in pieces):
            raise ValueError('hidden or non-relative path is prohibited')
        entry = self.initial_tree.get(path)
        if path == 'final_report.json':
            state = (self.workspace / path).lstat()
            if not stat.S_ISREG(state.st_mode):
                raise ValueError('report path must be a regular file')
            entry = {'kind': 'file', 'bytes': state.st_size}
        if entry is None or entry['kind'] != 'file':
            raise ValueError('read_file requires a frozen ordinary file or the published report')
        if Path(path).suffix.lower() in ('.db', '.sqlite', '.sqlite3'):
            raise ValueError('database files require a registered producer')
        if entry['bytes'] > MAX_TEXT_BYTES:
            raise ValueError('read_file byte limit exceeded')
        with (self.workspace / path).open('rb') as stream:
            body = stream.read(MAX_TEXT_BYTES + 1)
        if body.startswith(b'SQLite format 3\x00'):
            raise ValueError('database files require a registered producer')
        if len(body) > MAX_TEXT_BYTES:
            raise ValueError('read_file byte limit exceeded')
        return {'path': path, 'content': body.decode('utf-8')}

    def _run(self, result_id, path, action):
        if self.programs.get(result_id) != path:
            raise ValueError('program/result pair is not registered')
        source = self._read_file(path)['content']
        if hashlib.sha256(source.encode('utf-8')).hexdigest() != self.source_hashes[result_id]:
            raise ValueError('program changed since executor initialization')
        self._run_sequence += 1
        context = _Context(self, self._run_sequence, result_id)
        action['observations'], action['parent_reads'] = context.observations, context.parent_reads
        observed_source = context.read_text(path)
        if observed_source != source:
            raise ValueError('program changed before compilation')
        # The only executable text is the current frozen, trusted fixture source.
        # No user code, shell command or tool argument is evaluated.
        namespace = {'__name__': '__observed_live_fixture__',
                     '__file__': str(self.workspace / path)}
        exec(compile(source, str(self.workspace / path), 'exec'), namespace)
        if not callable(namespace.get('produce')):
            raise ValueError('producer must define produce(ctx)')
        value = namespace['produce'](context)
        if context.failed is not None:
            raise ValueError('producer caught a failed mediated call: ' + context.failed)
        encoded = _canonical(value)
        if len(encoded) > observed_resume.MAX_OUTPUT_BYTES:
            raise ValueError('result output byte limit exceeded')
        value = _strict_json(encoded)
        for receipt in context.observations:
            end = self._budget.observe(self.workspace, receipt['selector'],
                                       self.environment, HMAC_KEY)
            if end['fact'] != receipt['fact']:
                raise ValueError('producer input changed during execution')
        self._verify_inputs()
        self.cache[result_id] = copy.deepcopy(value)
        return {'id': result_id, 'program': path,
                'observations': [o['id'] for o in context.observations],
                'parents': context.parents, 'value': value, 'output_sha256': _sha(value)}

    def _publish(self, content):
        if not isinstance(content, str) or len(content.encode('utf-8')) > MAX_TEXT_BYTES:
            raise ValueError('report must be a bounded JSON string')
        value = _strict_json(content)
        if not isinstance(value, dict):
            raise ValueError('report must be a JSON object')
        body = _canonical(value) + b'\n'
        if len(body) > MAX_TEXT_BYTES:
            raise ValueError('serialized report byte limit exceeded')
        destination = self.workspace / 'final_report.json'
        # _verify_inputs rejects symlinks and special files before reaching here.
        destination.write_bytes(body)
        return {'path': 'final_report.json', 'bytes': len(body),
                'sha256': hashlib.sha256(body).hexdigest()}

    def execute(self, call):
        started = time.perf_counter()
        if not isinstance(call, dict):
            raise ValueError('tool call must be an object')
        function = call.get('function', call)
        if not isinstance(function, dict):
            raise ValueError('tool function must be an object')
        name, arguments = function.get('name'), function.get('arguments')
        action = {'name': name, 'arguments': copy.deepcopy(arguments),
                  'status': 'started', 'observations': [], 'parent_reads': []}
        self.actions.append(action)
        before = self.cost
        try:
            self._verify_inputs()
            if isinstance(arguments, str):
                arguments = _strict_json(arguments)
            schemas = {'read_file': {'path'}, 'run_observed_program': {'result_id', 'path'},
                       'publish_report': {'content'}}
            if name not in schemas or type(arguments) is not dict or set(arguments) != schemas[name]:
                raise ValueError('unknown tool or invalid tool argument fields')
            if name == 'read_file':
                output = self._read_file(arguments['path'])
                action['text_read'] = {'path': arguments['path'],
                    'bytes': len(output['content'].encode('utf-8')),
                    'sha256': hashlib.sha256(output['content'].encode('utf-8')).hexdigest()}
            elif name == 'run_observed_program':
                output = self._run(arguments['result_id'], arguments['path'], action)
            else:
                output = self._publish(arguments['content'])
            self._verify_inputs()
            action['status'], action['output_sha256'] = 'ok', _sha(output)
            return copy.deepcopy(output)
        except Exception as error:
            action['status'], action['error_type'], action['error'] = 'error', type(error).__name__, str(error)
            raise
        finally:
            action['elapsed_seconds'] = time.perf_counter() - started
            action['receipt_cost'] = {key: self._budget.cost[key] - before[key]
                                      for key in self._budget.cost}


def evaluate(workspace, expected_report, final_message):
    """Validate actual artifact and strict final JSON separately; never repair.

    ``final_message`` may be the content string or a full assistant dictionary.
    A full message must be an assistant final response without pending tools.
    """
    errors, artifact_ok, final_message_ok = [], False, False
    try:
        artifact = Path(workspace) / 'final_report.json'
        state = artifact.lstat()
        if not stat.S_ISREG(state.st_mode) or state.st_size > MAX_TEXT_BYTES:
            raise ValueError('report artifact is not a bounded regular file')
        artifact_value = _strict_json(artifact.read_text(encoding='utf-8'))
        artifact_ok = _canonical(artifact_value) == _canonical(expected_report)
        if not artifact_ok:
            errors.append('artifact differs from registered current report')
    except (OSError, ValueError, TypeError, UnicodeError) as error:
        errors.append('artifact: ' + type(error).__name__ + ': ' + str(error))
    try:
        if isinstance(final_message, dict):
            if final_message.get('role') != 'assistant' or final_message.get('tool_calls'):
                raise ValueError('expected a final assistant message')
            final_message = final_message.get('content')
        if not isinstance(final_message, str) or len(final_message.encode('utf-8')) > MAX_TEXT_BYTES:
            raise ValueError('final response must be bounded JSON text')
        final_value = _strict_json(final_message)
        final_message_ok = _canonical(final_value) == _canonical(expected_report)
        if not final_message_ok:
            errors.append('final response differs from registered current report')
    except (ValueError, TypeError, UnicodeError) as error:
        errors.append('final response: ' + type(error).__name__ + ': ' + str(error))
    return {'artifact_ok': artifact_ok, 'final_message_ok': final_message_ok,
            'success': artifact_ok and final_message_ok, 'errors': errors}
