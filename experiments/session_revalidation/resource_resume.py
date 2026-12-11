"""Declared, typed local-resource revalidation for a paused conversation.

The declaration is a caller-supplied scope, not inferred execution provenance.
Facts are captured at pause time, not at historical result production time.
Unchanged selected facts do not certify correctness, completeness or future
execution. No model, business command, package import, repair or retry is used.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import time

from experiments.session_revalidation import resource_adapters as adapters


SCHEMA = 'resource-resume/1'
MAX_HISTORY_BYTES = 8 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_RESULTS = 128
MAX_EDGES = 256
_ID = re.compile(r'[A-Za-z][A-Za-z0-9_.:-]{0,63}\Z')


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _bounded(value, maximum, label):
    raw = _json(value)
    if len(raw) > maximum:
        raise ValueError(label + ' exceeds byte budget')
    return raw


def _id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError('invalid declaration id')
    return value


def _ids(values, label):
    if not isinstance(values, list):
        raise ValueError(label + ' must be a list')
    checked = [_id(v) for v in values]
    if len(set(checked)) != len(checked):
        raise ValueError('duplicate ' + label)
    return checked


def _fields(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError('invalid ' + label + ' fields')


def _manifest(value):
    raw = _bounded(value, MAX_MANIFEST_BYTES, 'manifest')
    value = json.loads(raw)  # Freeze the caller's mutable objects.
    _fields(value, ('schema', 'provenance', 'resources', 'results', 'goals',
                    'requirements'), 'manifest')
    if value['schema'] != SCHEMA or value['provenance'] != 'caller_declared':
        raise ValueError('unsupported schema or dependency provenance')
    resources, results, requirements = {}, {}, {}
    for label, maximum in [('resources', 32), ('results', MAX_RESULTS),
                           ('requirements', 32)]:
        if not isinstance(value[label], list) or len(value[label]) > maximum:
            raise ValueError(label + ' exceeds count budget or is not a list')
    for resource in value['resources']:
        if not isinstance(resource, dict) or resource.get('kind') not in adapters.SCHEMAS:
            raise ValueError('unsupported resource kind')
        _fields(resource, adapters.SCHEMAS[resource['kind']], 'resource')
        name = _id(resource['id'])
        if name in resources:
            raise ValueError('duplicate resource id')
        resources[name] = resource
    edges = 0
    for result in value['results']:
        _fields(result, ('id', 'inputs', 'parents'), 'result')
        name = _id(result['id'])
        if name in results:
            raise ValueError('duplicate result id or multiple producers')
        inputs, parents = _ids(result['inputs'], 'inputs'), _ids(result['parents'], 'parents')
        if set(inputs) - resources.keys():
            raise ValueError('unknown resource input')
        edges += len(inputs) + len(parents)
        results[name] = result
    for result in results.values():
        if set(result['parents']) - results.keys():
            raise ValueError('unknown parent result')
    goals = _ids(value['goals'], 'goals')
    if not goals or set(goals) - results.keys():
        raise ValueError('goals must name existing results')
    for req in value['requirements']:
        if not isinstance(req, dict) or req.get('test') not in ('present', 'python_min'):
            raise ValueError('unsupported execution requirement')
        fields = ('id', 'resource', 'test')
        if req['test'] == 'python_min':
            fields += ('minimum',)
        _fields(req, fields, 'requirement')
        name = _id(req['id'])
        if name in requirements:
            raise ValueError('duplicate requirement id')
        if req['resource'] not in resources:
            raise ValueError('unknown requirement resource')
        kind = resources[req['resource']]['kind']
        if req['test'] == 'python_min':
            minimum = req['minimum']
            if kind != 'python' or not isinstance(minimum, list) or len(minimum) != 3 or any(
                    type(n) is not int or n < 0 for n in minimum):
                raise ValueError('python_min requires a python resource and three integers')
        elif kind == 'python':
            raise ValueError('python present requirement is unsupported; declare python_min')
        requirements[name] = req
        edges += 1
    if edges > MAX_EDGES:
        raise ValueError('dependency edge budget exceeded')
    ordered, visiting, done = [], set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError('dependency cycle')
        if name in done:
            return
        visiting.add(name)
        for parent in results[name]['parents']:
            visit(parent)
        visiting.remove(name)
        done.add(name)
        ordered.append(name)

    for name in results:  # Validate even the currently unselected graph.
        visit(name)
    selected = set()

    def select(name):
        if name in selected:
            return
        selected.add(name)
        for parent in results[name]['parents']:
            select(parent)

    for name in goals:
        select(name)
    selected_resources = {r for name in selected for r in results[name]['inputs']}
    selected_resources.update(req['resource'] for req in requirements.values())
    scope = {'provenance': 'caller_declared', 'baseline_time': 'pause',
             'selected_results': [n for n in ordered if n in selected],
             'selected_resources': sorted(selected_resources),
             'unselected_resources': sorted(resources.keys() - selected_resources),
             'unselected_results': sorted(results.keys() - selected),
             'coverage': 'Only declared selectors; no dependency-completeness or historical-correctness certification.'}
    return value, scope, len(raw)


def _history(messages):
    if not isinstance(messages, list) or len(messages) > 10000:
        raise ValueError('historical messages must be a bounded list')
    raw = _bounded(messages, MAX_HISTORY_BYTES, 'historical messages')
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
            'messages': len(messages)}


def _key(key):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError('hmac_key requires at least 32 bytes')


def _seal(value, key):
    _key(key)
    return hmac.new(key, b'resource-resume-checkpoint/1\0' + _json(value),
                    hashlib.sha256).hexdigest()


def _snapshots(workspace, resources, *, python, environment, package_roots,
               hmac_key, limits):
    # The two passes share the operation's hard read budget. This detects
    # ordinary concurrent changes; it is not an atomic multi-resource snapshot.
    first = adapters.snapshot(workspace, resources, python=python,
        environment=environment, package_roots=package_roots,
        hmac_key=hmac_key, limits=limits)
    remaining = dict(adapters.HARD_LIMITS)
    if limits is not None:
        remaining.update(limits)
    costs = {'files': 'file_reads', 'file_bytes': 'file_bytes',
             'directory_entries': 'directory_entries', 'sql_rows': 'sql_rows',
             'sql_serialized_bytes': 'sql_serialized_bytes', 'env_bytes': 'env_bytes'}
    for limit, counter in costs.items():
        remaining[limit] -= first['cost'][counter]
    second = adapters.snapshot(workspace, resources, python=python,
        environment=environment, package_roots=package_roots,
        hmac_key=hmac_key, limits=remaining)
    if first['facts'] != second['facts']:
        raise ValueError('selected resources changed during validation')
    cost = {k: first['cost'][k] + second['cost'][k] for k in costs.values()}
    for counter in ('env_queries', 'probe_calls', 'package_metadata', 'package_queries'):
        cost[counter] = first['cost'][counter] + second['cost'][counter]
    cost['snapshots'] = 2
    return second, cost


def capture(workspace, manifest, messages, *, python, environment,
            package_roots, hmac_key, limits=None):
    """Freeze explicit scope and pause-time facts; keep the key outside messages."""
    started = time.perf_counter()
    _key(hmac_key)
    declaration, scope, size = _manifest(manifest)
    history = _history(messages)
    resources = [r for r in declaration['resources'] if r['id'] in scope['selected_resources']]
    current, cost = _snapshots(workspace, resources, python=python,
        environment=environment, package_roots=package_roots,
        hmac_key=hmac_key, limits=limits)
    cost.update(history_bytes=history['bytes'], manifest_bytes=size,
                elapsed_seconds=time.perf_counter() - started)
    checkpoint = {'schema': SCHEMA, 'manifest': declaration, 'scope': scope,
                  'history': history, 'facts': current['facts'],
                  'provenance': current['provenance'], 'limits': limits,
                  'capture_cost': cost, 'model_calls': 0}
    checkpoint['authentication'] = _seal(checkpoint, hmac_key)
    return checkpoint


def _met(req, fact):
    if req['test'] == 'python_min':
        return tuple(fact['version']) >= tuple(req['minimum'])
    if fact['kind'] == 'env':
        return fact['present']
    return fact['exists']


def check(workspace, checkpoint, messages, *, python, environment,
          package_roots, hmac_key):
    """Inspect local state only; propagate pause-time drift over declared edges."""
    started = time.perf_counter()
    _key(hmac_key)
    raw = _bounded(checkpoint, MAX_MANIFEST_BYTES * 2, 'checkpoint')
    checkpoint = json.loads(raw)
    _fields(checkpoint, ('schema', 'manifest', 'scope', 'history', 'facts',
                        'provenance', 'limits', 'capture_cost', 'model_calls',
                        'authentication'), 'checkpoint')
    authentication = checkpoint.pop('authentication')
    if not isinstance(authentication, str) or not hmac.compare_digest(authentication, _seal(checkpoint, hmac_key)):
        raise ValueError('checkpoint authentication failed; changed checkpoint or wrong key')
    if checkpoint['schema'] != SCHEMA:
        raise ValueError('unsupported checkpoint schema')
    declaration, scope, size = _manifest(checkpoint['manifest'])
    if scope != checkpoint['scope']:
        raise ValueError('checkpoint scope mismatch')
    history = _history(messages)
    if history != checkpoint['history']:
        raise ValueError('historical messages changed')
    if set(checkpoint['facts']) != set(scope['selected_resources']):
        raise ValueError('checkpoint selected facts mismatch')
    resources = [r for r in declaration['resources'] if r['id'] in scope['selected_resources']]
    current, cost = _snapshots(workspace, resources, python=python,
        environment=environment, package_roots=package_roots,
        hmac_key=hmac_key, limits=checkpoint['limits'])
    changed = sorted(r for r in scope['selected_resources']
                     if checkpoint['facts'][r] != current['facts'][r])
    affected, causes = set(), {}
    results = {r['id']: r for r in declaration['results']}
    for name in scope['selected_results']:
        result = results[name]
        direct = set(result['inputs']) & set(changed)
        inherited = set().union(*(set(causes.get(p, [])) for p in result['parents']))
        if direct or inherited:
            affected.add(name)
            causes[name] = sorted(direct | inherited)
    checks = [{'id': req['id'], 'resource': req['resource'],
               'test': req['test'], 'changed': req['resource'] in changed,
               'met': _met(req, current['facts'][req['resource']])}
              for req in declaration['requirements']]
    cost.update(history_bytes=history['bytes'], manifest_bytes=size,
                checkpoint_bytes=len(raw), elapsed_seconds=time.perf_counter() - started)
    return {'schema': SCHEMA, 'changed_resources': changed,
            'results_require_review': sorted(affected),
            'goal_results_require_review': sorted(affected & set(declaration['goals'])),
            'review_causes': causes, 'next_execution_checks': checks,
            'unmet_requirements': [r['id'] for r in checks if not r['met']],
            'scope': scope, 'facts': current['facts'],
            'provenance': current['provenance'], 'cost': cost,
            'model_calls': 0,
            'assurance': 'Comparison since pause only. A met requirement proves only its predicate; unchanged facts do not prove task correctness, importability or complete dependency coverage.',
            'consistency': 'Two matching sequential snapshots; not an atomic snapshot and not a change log.',
            'physical_io': 'Not measured; file bytes count userspace hash/metadata reads and SQL rows count serialized logical values.'}


def render(bundle):
    """Small model-facing notice; resource values, hashes and paths stay local."""
    return json.dumps({'kind': 'declared_resource_revalidation',
        'changed_resources': bundle['changed_resources'],
        'results_require_review': bundle['results_require_review'],
        'next_execution_checks': bundle['next_execution_checks'],
        'scope': 'Selected declared dependencies, compared with pause-time state.',
        'limitations': 'No completeness or correctness guarantee; requirement predicates only.'},
        ensure_ascii=False, separators=(',', ':'))
