"""Bounded, executable claims over observed local resources.

The expression interpreter discovers dependencies from its actual DAG; it never
executes arbitrary Python or guesses whether a natural-language claim follows.
The caller supplies the claim contract and requested output IDs. This is NOT an
automatic natural-language contract compiler. A valid result covers only those
outputs, at the sampled time, in a quiescent workspace. Two matching observations
detect ordinary races but do not create an atomic filesystem/SQL snapshot.

Old transcript bytes remain immutable. Certificates authenticate their binding
to a contract and transcript, not the semantic adequacy of a user-authored task.
Unsupported input and any read/parse/evaluation error propagate without retry.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import hmac
import math
import re
import time

from experiments.concord_migration.transport import canonical, _strict_json
from experiments.session_revalidation.observed_resume import _Budget

SCHEMA = 'executable-claims/1'
ID = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}\Z')
ARITY = {'json': 1, 'field': 1, 'column': 1, 'count': 1, 'sum': 1,
         'mean': 1, 'ge': 2, 'eq': 2, 'add': 2, 'and': 2, 'or': 2,
         'not': 1, 'exists': 1}


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _key(key):
    if type(key) is not bytes or len(key) < 32:
        raise ValueError('local certificate key must contain at least 32 bytes')


def _seal(body, key):
    _key(key)
    return hmac.new(key, SCHEMA.encode() + b'\0' + canonical(body), hashlib.sha256).hexdigest()


def _bounded(value, maximum, label):
    if len(canonical(value)) > maximum:
        raise ValueError(label + ' exceeds byte budget')


def _wire(value):
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return value.numerator
        return {'rational': [value.numerator, value.denominator]}
    if isinstance(value, list):
        return [_wire(v) for v in value]
    if isinstance(value, dict):
        return {k: _wire(v) for k, v in value.items()}
    return value


def _number(value):
    if type(value) is int or isinstance(value, Fraction):
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction(str(value))
    raise ValueError('numeric operator requires finite numbers, not booleans')


def validate(contract, goals):
    if type(contract) is not dict or set(contract) != {'schema', 'nodes', 'outputs'}:
        raise ValueError('invalid contract fields')
    if contract['schema'] != SCHEMA:
        raise ValueError('unsupported contract schema')
    _bounded(contract, 65536, 'contract')
    nodes, outputs = contract['nodes'], contract['outputs']
    if type(nodes) is not dict or not 1 <= len(nodes) <= 256:
        raise ValueError('contract requires 1 to 256 nodes')
    seen = set(nodes)
    for name, node in nodes.items():
        if not ID.fullmatch(name) or type(node) is not dict:
            raise ValueError('invalid node identifier or definition')
        op = node.get('op')
        if op == 'observe':
            if set(node) != {'op', 'selector'} or type(node['selector']) is not dict:
                raise ValueError('invalid observation node')
            if node['selector'].get('kind') not in {'file', 'directory_members', 'sqlite_select'}:
                raise ValueError('unsupported resource kind')
        elif op == 'constant':
            if set(node) != {'op', 'value'}:
                raise ValueError('invalid constant node')
        elif op in ARITY:
            fields = {'op', 'args'} | ({'key'} if op in {'field', 'column'} else set())
            args = node.get('args')
            if (set(node) != fields or type(args) is not list or len(args) != ARITY[op]
                    or any(type(a) is not str or a not in seen for a in args)):
                raise ValueError('node arguments must refer to known nodes')
            if 'key' in fields and (type(node['key']) is not str or not node['key']):
                raise ValueError('field key must be nonempty text')
        else:
            raise ValueError('unsupported expression operator')
    for label, ids in (('outputs', outputs), ('goals', goals)):
        if (type(ids) is not list or not ids or any(type(i) is not str or i not in nodes for i in ids)
                or len(ids) != len(set(ids))):
            raise ValueError(label + ' must contain unique known node IDs')
    if not set(goals) <= set(outputs):
        raise ValueError('requested output is outside the declared contract')
    selected, visiting, ordered = set(), set(), []

    def visit(name):
        if name not in selected:
            if name in visiting:
                raise ValueError('cyclic claim dependencies')
            visiting.add(name)
            for parent in nodes[name].get('args', []):
                visit(parent)
            visiting.remove(name)
            selected.add(name)
            ordered.append(name)

    # Verify cycles even in currently unselected contract nodes.
    for name in sorted(nodes):
        visit(name)
    selected.clear()
    ordered.clear()
    for name in goals:
        visit(name)
    return ordered


def _equal(left, right):
    numeric = lambda v: type(v) in (int, float) or isinstance(v, Fraction)
    if numeric(left) and numeric(right):
        return _number(left) == _number(right)
    if type(left) is not type(right):
        return False
    if type(left) is list:
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if type(left) is dict:
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    return left == right


def _apply(node, values):
    op = node['op']
    args = [values[a] for a in node.get('args', [])]
    if op == 'constant':
        return copy.deepcopy(node['value'])
    if op == 'json':
        if type(args[0]) is not str:
            raise ValueError('JSON input must be a present UTF-8 text file')
        return _strict_json(args[0])
    if op == 'field':
        if type(args[0]) is not dict:
            raise ValueError('field requires an object')
        return args[0][node['key']]
    if op == 'column':
        if type(args[0]) is not list or any(type(v) is not dict for v in args[0]):
            raise ValueError('column requires a list of objects')
        return [v[node['key']] for v in args[0]]
    if op in {'count', 'sum', 'mean'}:
        if type(args[0]) is not list:
            raise ValueError(op + ' requires a list')
        if op == 'count':
            return len(args[0])
        total = sum((_number(v) for v in args[0]), Fraction(0))
        if op == 'sum':
            return total
        if not args[0]:
            raise ValueError('mean of empty input is undefined')
        return total / len(args[0])
    if op in {'ge', 'add'}:
        left, right = map(_number, args)
        return left >= right if op == 'ge' else left + right
    if op == 'eq':
        return _equal(args[0], args[1])
    if op in {'and', 'or', 'not'}:
        if any(type(a) is not bool for a in args):
            raise ValueError('logical operators require booleans')
        if op == 'not':
            return not args[0]
        return all(args) if op == 'and' else any(args)
    if op == 'exists':
        return args[0] is not None
    raise AssertionError('unreachable validated operator')


def evaluate(workspace, contract, goals, *, key, limits=None):
    """Re-evaluate the goal slice, deduplicating identical resource selectors.

    Both validation passes are charged to one shared I/O budget. Raw values are
    transient; only selected output values and source facts leave this function.
    A read-only observer or evaluator error returns no partial successful result.
    """
    _key(key)
    selected = validate(contract, goals)
    budget = _Budget(limits)
    start = time.perf_counter()
    passes = []
    for _ in range(2):
        values, deps, reads = {}, {}, {}
        for name in selected:
            node = contract['nodes'][name]
            if node['op'] == 'observe':
                selector_id = digest(node['selector'])
                if selector_id not in reads:
                    reads[selector_id] = budget.observe(workspace, node['selector'], {}, key)
                values[name] = reads[selector_id]['value']
                deps[name] = {selector_id}
            else:
                values[name] = _apply(node, values)
                deps[name] = set().union(*(deps[a] for a in node.get('args', [])))
            _bounded(_wire(values[name]), 1024 * 1024, 'intermediate value')
        output = {name: _wire(values[name]) for name in goals}
        _bounded(output, 16384, 'selected outputs')
        facts = {i: {'selector': r['selector'], 'fact': r['fact']} for i, r in reads.items()}
        passes.append({'values': output, 'facts': facts,
                       'dependencies': {g: sorted(deps[g]) for g in goals}})
    if passes[0] != passes[1]:
        raise ValueError('resource observations changed during claim validation')
    return {**passes[1], 'selected_nodes': selected, 'cost': budget.cost,
            'elapsed_seconds': time.perf_counter() - start, 'model_calls': 0}


def capture(workspace, contract, history, *, key, limits=None):
    _bounded(history, 8 * 1024 * 1024, 'history')
    if type(history) is not list:
        raise ValueError('history must be a list')
    result = evaluate(workspace, contract, contract['outputs'], key=key, limits=limits)
    body = {'schema': SCHEMA, 'contract_sha256': digest(contract),
            'history_sha256': digest(history), 'values': result['values'],
            'facts': result['facts'], 'dependencies': result['dependencies']}
    return {'body': body, 'hmac_sha256': _seal(body, key)}, result


def resume(workspace, contract, history, checkpoint, goals, *, key, limits=None):
    _bounded(checkpoint, 1024 * 1024, 'checkpoint')
    _bounded(history, 8 * 1024 * 1024, 'history')
    if type(checkpoint) is not dict or set(checkpoint) != {'body', 'hmac_sha256'}:
        raise ValueError('invalid checkpoint envelope')
    body = checkpoint['body']
    if not isinstance(checkpoint['hmac_sha256'], str) or not hmac.compare_digest(
            checkpoint['hmac_sha256'], _seal(body, key)):
        raise ValueError('checkpoint authentication failed')
    if body['schema'] != SCHEMA or body['contract_sha256'] != digest(contract):
        raise ValueError('claim contract changed; prior certificate does not apply')
    if body['history_sha256'] != digest(history):
        raise ValueError('original history binding changed')
    current = evaluate(workspace, contract, goals, key=key, limits=limits)
    changed_sources = [i for i, f in current['facts'].items() if f != body['facts'].get(i)]
    changed_outputs = [g for g in goals if canonical(current['values'][g]) != canonical(body['values'][g])]
    confirmation = {'scope': goals, 'current': current['values'],
                    'changed_outputs': changed_outputs,
                    'assurance': 'Only these executable outputs were checked; no other old statement is certified.'}
    return {**current, 'changed_sources': changed_sources, 'changed_outputs': changed_outputs,
            'unchanged_despite_source_change': [g for g in goals if g not in changed_outputs
                and set(current['dependencies'][g]) & set(changed_sources)],
            'confirmation': confirmation}
