"""Execution-time receipts for an explicit, trusted Python tool boundary.

run() compiles the exact source text it records and calls produce(ctx). Reads
through ctx automatically become observations; ctx.result() records parent
edges. This is not a sandbox or tracing of arbitrary Python I/O/imports/globals.
check() only replays bounded read selectors, never producer programs. Result
reuse is a candidate within the mediated scope, not proof of correctness.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from functools import wraps
from pathlib import Path
import re
import time

from experiments.session_revalidation import receipt_tools


SCHEMA = 'observed-resume/1'
MAX_STEPS = 32
MAX_OBSERVATIONS = 128
MAX_CALLS = 512
MAX_OUTPUT_BYTES = 256 * 1024
MAX_LEDGER_BYTES = 4 * 1024 * 1024
MAX_HISTORY_BYTES = 8 * 1024 * 1024
_ID = re.compile(r'[A-Za-z][A-Za-z0-9_.:-]{0,63}\Z')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _clone(value):
    return json.loads(canonical(value))


def _bounded(value, limit, label):
    body = canonical(value)
    if len(body) > limit:
        raise ValueError(label + ' byte limit exceeded')
    return body


def _digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError('invalid result identifier')
    return value


def _key(key):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError('HMAC key must have at least 32 bytes')


def _seal(value, key):
    _key(key)
    return hmac.new(key, b'observed-resume/1\0' + canonical(value), hashlib.sha256).hexdigest()


def _history(messages):
    if not isinstance(messages, list) or len(messages) > 10000:
        raise ValueError('history must be a bounded message list')
    body = _bounded(messages, MAX_HISTORY_BYTES, 'history')
    return {'sha256': hashlib.sha256(body).hexdigest(), 'bytes': len(body),
            'messages': len(messages)}


class _Budget:
    def __init__(self, limits=None):
        self.limits = dict(receipt_tools.HARD_LIMITS)
        if limits is not None:
            if not isinstance(limits, dict) or set(limits) - set(self.limits):
                raise ValueError('unknown receipt limit')
            for name, value in limits.items():
                if type(value) is not int or not 0 <= value <= self.limits[name]:
                    raise ValueError('receipt limits can only lower hard bounds')
                self.limits[name] = value
        self.cost = {counter: 0 for counter in receipt_tools.LIMIT_COUNTERS.values()}
        self.cost.update(env_queries=0, observe_calls=0, parent_reads=0)

    def observe(self, workspace, selector, environment, key):
        if self.cost['observe_calls'] >= MAX_CALLS:
            raise ValueError('observation call budget exceeded')
        remaining = {name: self.limits[name] - self.cost[counter]
                     for name, counter in receipt_tools.LIMIT_COUNTERS.items()}
        self.cost['observe_calls'] += 1
        result = receipt_tools.observe(workspace, selector, environment=environment,
                                       hmac_key=key, limits=remaining)
        for counter, amount in result['cost'].items():
            if type(amount) is not int or amount < 0:
                raise ValueError('invalid observation cost counter')
            self.cost[counter] = self.cost.get(counter, 0) + amount
        return result


def _current(workspace, observations, budget, environment, key):
    # Share current reads across identical selectors while retaining each
    # observation's distinct production fact and owning result.
    current, sampled = {}, {}
    for observation in observations:
        selector_key = canonical(observation['selector'])
        if selector_key not in sampled:
            sampled[selector_key] = budget.observe(workspace, observation['selector'], environment, key)['fact']
        current[observation['id']] = _clone(sampled[selector_key])
    return current


def _stable_current(workspace, observations, budget, environment, key):
    first = _current(workspace, observations, budget, environment, key)
    second = _current(workspace, observations, budget, environment, key)
    if first != second:
        raise ValueError('observations changed during validation')
    return second


def _scope(steps, observations, goals):
    if not isinstance(goals, list) or not goals or len(goals) != len(set(goals)):
        raise ValueError('goals must be a nonempty unique list')
    by_id = {s['id']: s for s in steps}
    if any(g not in by_id for g in goals):
        raise ValueError('unknown result goal')
    selected = set()

    def visit(name):
        if name not in selected:
            selected.add(name)
            for parent in by_id[name]['parents']:
                visit(parent)

    for name in goals:
        visit(name)
    ids = [s['id'] for s in steps if s['id'] in selected]
    wanted = {o for name in ids for o in by_id[name]['observations']}
    return {'selected_results': ids,
            'selected_observations': [o['id'] for o in observations if o['id'] in wanted],
            'unselected_results': [s['id'] for s in steps if s['id'] not in selected],
            'recorded_observations': len(observations),
            'coverage': 'mediated_calls_only', 'baseline_time': 'each_observation_at_production'}


def _impact(steps, scope, changed):
    direct, affected = [], []
    selected, changed = set(scope['selected_results']), set(changed)
    for step in steps:
        if step['id'] not in selected:
            continue
        is_direct = bool(set(step['observations']) & changed)
        if is_direct:
            direct.append(step['id'])
        if is_direct or set(step['parents']) & set(affected):
            affected.append(step['id'])
    return direct, affected


def _tool_payload(step):
    return {k: step[k] for k in ('id', 'program', 'observations', 'parents',
                                 'value', 'output_sha256')}


def _assistant_message(step):
    return {'role': 'assistant', 'content': None, 'tool_calls': [{
        'id': 'observed:' + step['id'], 'type': 'function', 'function': {
            'name': 'run_observed_program',
            'arguments': canonical({'result_id': step['id'], 'path': step['program']}).decode()}}]}


def _tool_message(step):
    return {'role': 'tool', 'tool_call_id': 'observed:' + step['id'],
            'content': canonical(_tool_payload(step)).decode()}


def _validate_records(steps, observations, messages):
    if not isinstance(steps, list) or not 0 < len(steps) <= MAX_STEPS:
        raise ValueError('invalid step ledger')
    if not isinstance(observations, list) or len(observations) > MAX_OBSERVATIONS:
        raise ValueError('invalid observation ledger')
    by_observation, used, seen, indices = {}, set(), set(), set()
    for index, observation in enumerate(observations, 1):
        if set(observation) != {'id', 'result_id', 'selector', 'fact'} or observation['id'] != 'o' + str(index):
            raise ValueError('invalid observation sequence or fields')
        by_observation[observation['id']] = observation
    for step in steps:
        if set(step) != {'id', 'program', 'observations', 'parents', 'value',
                          'output_sha256', 'message_index'}:
            raise ValueError('invalid result fields')
        name = _identifier(step['id'])
        if name in seen:
            raise ValueError('duplicate result')
        if not isinstance(step['parents'], list) or len(step['parents']) != len(set(step['parents'])) or set(step['parents']) - seen:
            raise ValueError('parent must be an earlier result')
        ids = step['observations']
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            raise ValueError('result observations must include producer source')
        for identifier in ids:
            if identifier not in by_observation or identifier in used or by_observation[identifier]['result_id'] != name:
                raise ValueError('observation ownership mismatch')
            used.add(identifier)
        source = by_observation[ids[0]]
        if source['selector'] != {'kind': 'file', 'path': step['program']} or not source['fact'].get('exists'):
            raise ValueError('producer source observation missing')
        _bounded(step['value'], MAX_OUTPUT_BYTES, 'result output')
        if _digest(step['value']) != step['output_sha256']:
            raise ValueError('result output binding mismatch')
        index = step['message_index']
        if type(index) is not int or not 1 <= index < len(messages) or index in indices or index - 1 in indices:
            raise ValueError('invalid tool message index')
        if messages[index - 1] != _assistant_message(step) or messages[index] != _tool_message(step):
            raise ValueError('recorded result does not match actual tool messages')
        indices.update((index - 1, index))
        seen.add(name)
    if used != by_observation.keys():
        raise ValueError('orphan observations in ledger')


def _mediated(function):
    @wraps(function)
    def guarded(self, *args, **kwargs):
        try:
            self._live()
            return function(self, *args, **kwargs)
        except BaseException as error:
            if self._recorder._failure is None:
                self._recorder._failure = {'result_id': self._result_id,
                    'stage': 'mediated_tool', 'type': type(error).__name__}
            raise
    return guarded


class _Context:
    def __init__(self, recorder, result_id):
        self._recorder, self._result_id = recorder, result_id
        self.observations, self.parents, self._selectors = [], [], {}

    def _live(self):
        if self._recorder._active is not self or self._recorder._failure is not None:
            raise ValueError('producer context is inactive or failed')

    @_mediated
    def _read(self, selector):
        self._live()
        recorder = self._recorder
        observation = recorder._budget.observe(recorder.workspace, selector, recorder.environment, recorder._key)
        cache_key = canonical(observation['selector'])
        if cache_key in self._selectors:
            if self._selectors[cache_key]['fact'] != observation['fact']:
                raise ValueError('same selector changed during production')
        else:
            if len(recorder._observations) >= MAX_OBSERVATIONS:
                raise ValueError('observation ledger budget exceeded')
            receipt = {'id': 'o' + str(len(recorder._observations) + 1),
                       'result_id': self._result_id,
                       'selector': _clone(observation['selector']),
                       'fact': _clone(observation['fact'])}
            recorder._observations.append(receipt)
            self.observations.append(receipt['id'])
            self._selectors[cache_key] = receipt
        return _clone(observation['value'])

    def read_text(self, path):
        return self._read({'kind': 'file', 'path': path})

    @_mediated
    def read_json(self, path):
        text = self.read_text(path)
        if text is None:
            raise FileNotFoundError('JSON input is missing')
        return json.loads(text)

    def env(self, name):
        return self._read({'kind': 'env', 'name': name})

    def members(self, path, pattern):
        return self._read({'kind': 'directory_members', 'path': path, 'pattern': pattern})

    def select_rows(self, path, table, columns, where_eq):
        return self._read({'kind': 'sqlite_select', 'path': path, 'table': table,
                           'columns': columns, 'where_eq': where_eq})

    @_mediated
    def result(self, identifier):
        self._live()
        self._recorder._budget.cost['parent_reads'] += 1
        if self._recorder._budget.cost['parent_reads'] > MAX_CALLS:
            raise ValueError('parent read budget exceeded')
        steps = {s['id']: s for s in self._recorder._steps}
        if identifier not in steps:
            raise ValueError('unknown or unfinished parent result')
        if identifier not in self.parents:
            self.parents.append(identifier)
        return _clone(steps[identifier]['value'])


class Recorder:
    """Run trusted local produce(ctx) programs, recording mediated observations.

    The lifetime has one cumulative observation budget. A failed step poisons
    the recorder. No partial result is published and pause is then prohibited.
    Producer CPU/time and unmediated I/O are not bounded by this tool interface.
    """
    def __init__(self, workspace, *, environment, hmac_key, messages=None, limits=None):
        _key(hmac_key)
        self.workspace = Path(workspace).resolve(strict=True)
        self.environment, self._key = environment, hmac_key
        self._budget = _Budget(limits)
        self._messages = _clone(messages if messages is not None else [])
        _history(self._messages)
        self._steps, self._observations = [], []
        self._active, self._failure, self._paused = None, None, False
        self._record_elapsed = 0.0

    @property
    def messages(self):
        return _clone(self._messages)

    def _ready(self):
        if self._failure is not None or self._active is not None or self._paused:
            raise ValueError('recorder failed, active or already paused')

    def run(self, result_id, program_path):
        self._ready()
        started = time.perf_counter()
        _identifier(result_id)
        if result_id in {s['id'] for s in self._steps} or len(self._steps) >= MAX_STEPS:
            raise ValueError('duplicate result or step budget exceeded')
        call_id = 'observed:' + result_id
        for message in self._messages:
            if isinstance(message, dict) and (message.get('tool_call_id') == call_id or any(
                    isinstance(call, dict) and call.get('id') == call_id
                    for call in (message.get('tool_calls') or []))):
                raise ValueError('tool call id collides with existing history')
        context = _Context(self, result_id)
        self._active = context
        try:
            source = context.read_text(program_path)
            if source is None:
                raise FileNotFoundError('producer program missing')
            namespace = {'__name__': '__observed_program__',
                         '__file__': str(self.workspace / program_path)}
            exec(compile(source, str(self.workspace / program_path), 'exec'), namespace)
            function = namespace.get('produce')
            if not callable(function):
                raise ValueError('producer program must define produce(ctx)')
            produced = function(context)
            if self._failure is not None:
                raise ValueError('producer caught a failed mediated tool call: ' + self._failure['type'])
            value = json.loads(_bounded(produced, MAX_OUTPUT_BYTES, 'result output'))
            observed = [o for o in self._observations if o['id'] in context.observations]
            end = _current(self.workspace, observed, self._budget, self.environment, self._key)
            if any(end[o['id']] != o['fact'] for o in observed):
                raise ValueError('inputs changed during production')
            step = {'id': result_id, 'program': program_path,
                    'observations': list(context.observations), 'parents': list(context.parents),
                    'value': value, 'output_sha256': _digest(value),
                    'message_index': len(self._messages) + 1}
            appended = self._messages + [_assistant_message(step), _tool_message(step)]
            _history(appended)
            _bounded({'steps': self._steps + [step], 'observations': self._observations},
                     MAX_LEDGER_BYTES, 'recorded ledger')
            self._steps.append(step)
            self._messages = appended
            return _clone(value)
        except BaseException as error:
            if self._failure is None:
                self._failure = {'result_id': result_id, 'type': type(error).__name__}
            raise
        finally:
            self._active = None
            self._record_elapsed += time.perf_counter() - started

    def pause(self, goals):
        self._ready()
        _validate_records(self._steps, self._observations, self._messages)
        scope = _scope(self._steps, self._observations, goals)
        selected = [o for o in self._observations if o['id'] in scope['selected_observations']]
        record_cost = dict(self._budget.cost, elapsed_seconds=self._record_elapsed)
        budget, started = _Budget(self._budget.limits), time.perf_counter()
        try:
            facts = _stable_current(self.workspace, selected, budget, self.environment, self._key)
            changed = [o['id'] for o in selected if o['fact'] != facts[o['id']]]
            direct, affected = _impact(self._steps, scope, changed)
            history = _history(self._messages)
            cost = dict(budget.cost, elapsed_seconds=time.perf_counter() - started,
                        history_bytes=history['bytes'])
            checkpoint = {'schema': SCHEMA, 'steps': _clone(self._steps),
                'observations': _clone(self._observations), 'goals': _clone(goals),
                'scope': scope, 'pause_facts': facts, 'history': history,
                'pause_drift': {'changed_observations': changed, 'direct_results': direct,
                                'affected_results': affected},
                'limits': dict(self._budget.limits), 'record_cost': record_cost,
                'pause_cost': cost, 'model_calls': 0}
            _bounded(checkpoint, MAX_LEDGER_BYTES, 'checkpoint')
            checkpoint['authentication'] = _seal(checkpoint, self._key)
            self._paused = True
            return checkpoint
        except BaseException as error:
            self._failure = {'stage': 'pause', 'type': type(error).__name__}
            raise


def check(workspace, checkpoint, messages, *, environment, hmac_key):
    """Recheck selected observed reads, without executing producer programs."""
    started = time.perf_counter()
    _key(hmac_key)
    raw = _bounded(checkpoint, MAX_LEDGER_BYTES + 256, 'checkpoint')
    cp = json.loads(raw)
    if set(cp) != {'schema', 'steps', 'observations', 'goals', 'scope', 'pause_facts',
                  'history', 'pause_drift', 'limits', 'record_cost', 'pause_cost',
                  'model_calls', 'authentication'}:
        raise ValueError('invalid checkpoint fields')
    authentication = cp.pop('authentication')
    if not isinstance(authentication, str) or not hmac.compare_digest(authentication, _seal(cp, hmac_key)):
        raise ValueError('checkpoint authentication failed')
    if cp['schema'] != SCHEMA or cp['history'] != _history(messages):
        raise ValueError('checkpoint schema or original history changed')
    _validate_records(cp['steps'], cp['observations'], messages)
    scope = _scope(cp['steps'], cp['observations'], cp['goals'])
    if cp['scope'] != scope or set(cp['pause_facts']) != set(scope['selected_observations']):
        raise ValueError('checkpoint scope mismatch')
    observations = [o for o in cp['observations'] if o['id'] in scope['selected_observations']]
    budget = _Budget(cp['limits'])
    current = _stable_current(workspace, observations, budget, environment, hmac_key)
    historical = [o['id'] for o in observations if o['fact'] != current[o['id']]]
    paused = [o['id'] for o in observations if cp['pause_facts'][o['id']] != current[o['id']]]
    direct, affected = _impact(cp['steps'], scope, historical)
    reusable = [name for name in scope['selected_results'] if name not in affected]
    cost = dict(budget.cost, elapsed_seconds=time.perf_counter() - started,
                history_bytes=cp['history']['bytes'], checkpoint_bytes=len(raw))
    return {'schema': SCHEMA, 'changed_since_production': historical,
            'changed_since_pause': paused, 'direct_results_require_review': direct,
            'affected_results': affected,
            'goal_results_require_review': [g for g in cp['goals'] if g in affected],
            'reusable_result_ids': reusable, 'scope': scope, 'facts': current,
            'cost': cost, 'model_calls': 0,
            'assurance': 'Only mediated observations and result parents. Reuse candidates are not correctness or dependency-completeness guarantees.',
            'consistency': 'Quiescent resources required. Matching sequential samples do not prove atomicity or reveal intermediate ABA events.',
            'check_execution': 'Bounded read selectors including restricted SQL; no producer program execution.'}


def render(bundle):
    return json.dumps({'kind': 'observed_dependency_revalidation',
        'results_require_review': bundle['affected_results'],
        'changed_observations': bundle['changed_since_production'],
        'unchanged_within_mediated_scope': bundle['reusable_result_ids'],
        'scope': 'Selected results and their actually recorded tool reads; unmediated I/O excluded.'},
        ensure_ascii=False, separators=(',', ':'))
