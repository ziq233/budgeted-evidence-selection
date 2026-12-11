"""Source-derived, goal-sliced re-execution of a small read-only Python subset.

No eval/exec/import of the analysis program. The entire source is checked before
data access, including unselected expressions and untaken branches. Current
control flow determines current selectors; an old concrete read list is never
treated as a complete description of future dependencies.

This is deliberately not arbitrary Python or automatic natural-language goal
inference. The caller names return keys. Exact rational arithmetic and strict
boolean operators are part of this language, not general Python semantics.
Two matching passes require a quiescent workspace; they are not an atomic snapshot.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import hmac
import time

from experiments.claim_resume.core import _bounded, _equal, _key, _number, _wire, digest
from experiments.concord_migration.transport import canonical, _strict_json
from experiments.session_revalidation.observed_resume import _Budget

SCHEMA = 'source-derived-resume/1'
MAX_STEPS = 20000  # Shared by both verification passes.
BUILTINS = {'len', 'sum'}
METHODS = {'read_text': ('path',), 'read_json': ('path',),
           'members': ('path', 'pattern'),
           'select_rows': ('path', 'table', 'columns', 'where_eq')}
BINOPS = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div'}
COMPARE = {ast.Eq: 'eq', ast.NotEq: 'ne', ast.GtE: 'ge', ast.Gt: 'gt',
           ast.LtE: 'le', ast.Lt: 'lt'}


class UnsupportedProgram(ValueError):
    pass


def _name(name):
    return (isinstance(name, str) and name.isidentifier() and not name.startswith('_')
            and len(name) <= 64 and name not in BUILTINS | {'ctx'})


class Compiler:
    def __init__(self):
        self.definitions = {}
        self.serial = 0

    def fail(self, node, message):
        raise UnsupportedProgram(f'line {getattr(node, "lineno", 0)}: {message}')

    def expression(self, node, locals_=frozenset(), depth=0):
        if depth > 64:
            self.fail(node, 'expression nesting exceeds limit')
        self.serial += 1
        out = {'site': self.serial, 'line': node.lineno}
        child = lambda n, scope=locals_: self.expression(n, scope, depth + 1)
        if isinstance(node, ast.Constant):
            if type(node.value) not in (str, int, float, bool, type(None)):
                self.fail(node, 'only finite JSON literals are supported')
            _bounded(node.value, 65536, 'literal')
            out.update(op='constant', value=node.value)
        elif isinstance(node, ast.Name):
            if node.id not in locals_ and node.id not in self.definitions:
                self.fail(node, 'unknown, forward, or external name: ' + node.id)
            out.update(op='name', name=node.id)
        elif isinstance(node, ast.List):
            out.update(op='list', items=[child(v) for v in node.elts])
        elif isinstance(node, ast.Dict):
            keys = []
            for key in node.keys:
                if not isinstance(key, ast.Constant) or type(key.value) is not str:
                    self.fail(node, 'dictionary keys must be literal strings; no unpacking')
                keys.append(key.value)
            if len(keys) != len(set(keys)):
                self.fail(node, 'duplicate dictionary key')
            out.update(op='dict', keys=keys, items=[child(v) for v in node.values])
        elif isinstance(node, ast.Subscript):
            out.update(op='item', args=[child(node.value), child(node.slice)])
        elif isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            out.update(op=BINOPS[type(node.op)], args=[child(node.left), child(node.right)])
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            out.update(op=COMPARE[type(node.ops[0])], args=[child(node.left), child(node.comparators[0])])
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.Not, ast.USub, ast.UAdd):
            out.update(op={ast.Not: 'not', ast.USub: 'neg', ast.UAdd: 'pos'}[type(node.op)],
                       args=[child(node.operand)])
        elif isinstance(node, ast.BoolOp):
            out.update(op='and' if isinstance(node.op, ast.And) else 'or',
                       args=[child(v) for v in node.values])
        elif isinstance(node, ast.IfExp):
            out.update(op='if', args=[child(node.test), child(node.body), child(node.orelse)])
        elif isinstance(node, ast.ListComp):
            if len(node.generators) != 1:
                self.fail(node, 'one comprehension generator is supported')
            gen = node.generators[0]
            if gen.is_async or not isinstance(gen.target, ast.Name) or not _name(gen.target.id):
                self.fail(node, 'comprehension requires one simple local name')
            if gen.target.id in locals_ or gen.target.id in self.definitions:
                self.fail(node, 'comprehension shadowing is unsupported')
            scope = locals_ | {gen.target.id}
            out.update(op='comprehension', variable=gen.target.id, iterable=child(gen.iter),
                       filters=[child(v, scope) for v in gen.ifs], body=child(node.elt, scope))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BUILTINS:
                if len(node.args) != 1 or node.keywords:
                    self.fail(node, 'len/sum require exactly one positional argument')
                out.update(op=node.func.id, args=[child(node.args[0])])
            elif (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                  and node.func.value.id == 'ctx' and node.func.attr in METHODS):
                names = METHODS[node.func.attr]
                if len(node.args) > len(names):
                    self.fail(node, 'too many observation arguments')
                args = dict(zip(names, node.args))
                for keyword in node.keywords:
                    if keyword.arg not in names or keyword.arg in args:
                        self.fail(node, 'invalid or duplicate observation keyword')
                    args[keyword.arg] = keyword.value
                if set(args) != set(names):
                    self.fail(node, 'observation requires all named arguments')
                out.update(op='observe', method=node.func.attr,
                           arguments={name: child(args[name]) for name in names})
            else:
                self.fail(node, 'unmediated or unsupported function call')
        else:
            self.fail(node, 'unsupported expression: ' + type(node).__name__)
        return out


def compile_program(source):
    if type(source) is not str or len(source.encode()) > 65536:
        raise UnsupportedProgram('source must be present UTF-8 text within 64 KiB')
    tree = ast.parse(source)
    if sum(1 for _ in ast.walk(tree)) > 2048:
        raise UnsupportedProgram('source AST exceeds node limit')
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise UnsupportedProgram('program must contain exactly def produce(ctx)')
    fn = tree.body[0]
    args = fn.args
    if (fn.name != 'produce' or fn.decorator_list or fn.returns or fn.type_comment
            or getattr(fn, 'type_params', []) or args.posonlyargs or args.kwonlyargs
            or args.defaults or args.kw_defaults or args.vararg or args.kwarg
            or len(args.args) != 1 or args.args[0].arg != 'ctx' or args.args[0].annotation
            or args.args[0].type_comment):
        raise UnsupportedProgram('only undecorated, unannotated produce(ctx) is supported')
    if not fn.body or not isinstance(fn.body[-1], ast.Return) or not isinstance(fn.body[-1].value, ast.Dict):
        raise UnsupportedProgram('last statement must return a dictionary of named outputs')
    compiler = Compiler()
    for statement in fn.body[:-1]:
        if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name) or statement.type_comment):
            compiler.fail(statement, 'only single-assignment local bindings are supported')
        name = statement.targets[0].id
        if not _name(name) or name in compiler.definitions:
            compiler.fail(statement, 'invalid or reassigned local name')
        compiler.definitions[name] = compiler.expression(statement.value)
    returned = compiler.expression(fn.body[-1].value)
    keys = returned['keys']
    if not keys or len(keys) > 64 or any(not _name(k) for k in keys):
        raise UnsupportedProgram('return requires 1 to 64 distinct named outputs')
    plan = {'schema': SCHEMA, 'definitions': compiler.definitions,
            'outputs': dict(zip(keys, returned['items'])), 'expression_count': compiler.serial}
    _bounded(plan, 256 * 1024, 'compiled plan')
    return plan


@dataclass(frozen=True)
class Value:
    data: object
    dependencies: frozenset


def _typed(value):
    # Distinguish exact numbers from literal {"rational": [...]} JSON objects.
    if type(value) in (int, float) or isinstance(value, Fraction):
        number = _number(value)
        return ['number', number.numerator, number.denominator]
    if type(value) is list:
        return ['list', [_typed(v) for v in value]]
    if type(value) is dict:
        return ['object', {k: _typed(v) for k, v in value.items()}]
    return [type(value).__name__, value]


def _bool(value):
    if type(value) is not bool:
        raise ValueError('control flow requires an explicit boolean condition')
    return value


class Execution:
    def __init__(self, workspace, plan, budget, key, steps):
        self.workspace, self.plan, self.budget, self.key = workspace, plan, budget, key
        self.steps = steps
        self.cache, self.reads, self.branches = {}, {}, []

    def observe(self, selector):
        identity = digest(selector)
        if identity not in self.reads:
            self.reads[identity] = self.budget.observe(self.workspace, selector, {}, self.key)
        return Value(self.reads[identity]['value'], frozenset({identity}))

    def branch(self, node, choice, kind):
        self.branches.append({'site': node['site'], 'line': node['line'], 'kind': kind, 'choice': choice})

    def expression(self, node, locals_=None):
        self.steps[0] += 1
        if self.steps[0] > MAX_STEPS:
            raise ValueError('expression execution budget exceeded')
        value = self._expression(node, {} if locals_ is None else locals_)
        _bounded(_wire(value.data), 1024 * 1024, 'intermediate value')
        return value

    def _expression(self, node, locals_):
        child = lambda n: self.expression(n, locals_)
        op = node['op']
        if op == 'constant':
            return Value(node['value'], frozenset())
        if op == 'name':
            name = node['name']
            if name in locals_:
                return locals_[name]
            if name not in self.cache:
                # Top-level bindings do not inherit comprehension locals.
                self.cache[name] = self.expression(self.plan['definitions'][name])
            return self.cache[name]
        if op in {'list', 'dict'}:
            items = [child(v) for v in node['items']]
            data = [v.data for v in items]
            return Value(dict(zip(node['keys'], data)) if op == 'dict' else data,
                         frozenset().union(*(v.dependencies for v in items)))
        if op == 'if':
            condition = child(node['args'][0])
            choice = _bool(condition.data)
            self.branch(node, choice, 'if')
            selected = child(node['args'][1 if choice else 2])
            return Value(selected.data, condition.dependencies | selected.dependencies)
        if op in {'and', 'or'}:
            deps = frozenset()
            for argument in node['args']:
                value = child(argument)
                deps |= value.dependencies
                choice = _bool(value.data)
                self.branch(argument, choice, op)
                if (op == 'and' and not choice) or (op == 'or' and choice):
                    break
            return Value(choice, deps)
        if op == 'comprehension':
            iterable = child(node['iterable'])
            if type(iterable.data) is not list:
                raise ValueError('comprehension requires a list')
            result, deps = [], iterable.dependencies
            for item in iterable.data:
                scope = {**locals_, node['variable']: Value(item, iterable.dependencies)}
                included = True
                for condition in node['filters']:
                    checked = self.expression(condition, scope)
                    deps |= checked.dependencies  # Also retain failed-filter evidence.
                    included = _bool(checked.data)
                    self.branch(condition, included, 'filter')
                    if not included:
                        break
                if included:
                    value = self.expression(node['body'], scope)
                    deps |= value.dependencies
                    result.append(value.data)
            return Value(result, deps)
        if op == 'observe':
            args = {k: child(v) for k, v in node['arguments'].items()}
            selector = {k: v.data for k, v in args.items()}
            method = node['method']
            selector['kind'] = {'read_text': 'file', 'read_json': 'file',
                                'members': 'directory_members', 'select_rows': 'sqlite_select'}[method]
            observed = self.observe(selector)
            data = observed.data
            if method == 'read_json':
                if type(data) is not str:
                    raise ValueError('JSON observation requires a present UTF-8 file')
                data = _strict_json(data)
            return Value(data, observed.dependencies.union(*(v.dependencies for v in args.values())))
        args = [child(n) for n in node.get('args', [])]
        values = [v.data for v in args]
        deps = frozenset().union(*(v.dependencies for v in args))
        if op == 'item':
            container, index = values
            if not ((type(container) is dict and type(index) is str)
                    or (type(container) is list and type(index) is int)):
                raise ValueError('indexing requires an object/string key or list/integer index')
            data = container[index]
        elif op == 'len':
            if type(values[0]) not in (list, dict, str):
                raise ValueError('len requires a list, object, or string')
            data = len(values[0])
        elif op == 'sum':
            if type(values[0]) is not list:
                raise ValueError('sum requires a list')
            data = sum((_number(v) for v in values[0]), Fraction(0))
        elif op in {'eq', 'ne'}:
            data = _equal(*values) if op == 'eq' else not _equal(*values)
        elif op == 'not':
            data = not _bool(values[0])
        elif op in {'neg', 'pos'}:
            data = _number(values[0]) * (-1 if op == 'neg' else 1)
        elif op == 'add' and all(type(v) is str for v in values):
            data = values[0] + values[1]
        else:
            left, right = map(_number, values)
            if op == 'add':
                data = left + right
            elif op == 'sub':
                data = left - right
            elif op == 'mul':
                data = left * right
            elif op == 'div':
                data = left / right
            elif op == 'ge':
                data = left >= right
            elif op == 'gt':
                data = left > right
            elif op == 'le':
                data = left <= right
            elif op == 'lt':
                data = left < right
            else:
                raise AssertionError('unreachable compiled operation')
        return Value(data, deps)


def _goals(plan, goals):
    if (type(goals) is not list or not goals or any(type(g) is not str for g in goals)
            or len(goals) != len(set(goals)) or not set(goals) <= set(plan['outputs'])):
        raise ValueError('goals must be unique declared return keys')


def evaluate(workspace, program_path, goals=None, *, key, limits=None, expected_source=None):
    """Recompile the source, select return keys, and execute two consistent passes.

    Lazy, pure local bindings implement backward slicing. Unselected bindings
    are syntax-checked but not evaluated; success covers selected outputs only.
    Failed evaluation raises, with resume_cost/resume_steps attached for auditing.
    """
    _key(key)
    budget, steps, passes = _Budget(limits), [0], []
    started = time.perf_counter()
    try:
        for _ in range(2):
            execution = Execution(workspace, None, budget, key, steps)
            source = execution.observe({'kind': 'file', 'path': program_path})
            if type(source.data) is not str:
                raise ValueError('analysis program is missing')
            source_sha = hashlib.sha256(source.data.encode()).hexdigest()
            if expected_source is not None and source_sha != expected_source:
                raise ValueError('program source changed; new capture is required')
            plan = compile_program(source.data)
            selected = list(plan['outputs']) if goals is None else goals
            _goals(plan, selected)
            execution.plan = plan
            outputs = {g: execution.expression(plan['outputs'][g]) for g in selected}
            values = {g: _wire(v.data) for g, v in outputs.items()}
            _bounded(values, 16384, 'selected outputs')
            passes.append({'values': values, 'value_signatures': {g: digest(_typed(v.data)) for g, v in outputs.items()},
                           'dependencies': {g: sorted(v.dependencies | source.dependencies) for g, v in outputs.items()},
                           'facts': {k: {'selector': r['selector'], 'fact': r['fact']}
                                     for k, r in execution.reads.items()},
                           'branches': execution.branches, 'source_sha256': source_sha,
                           'plan_sha256': digest(plan), 'declared_outputs': list(plan['outputs']),
                           'evaluated_bindings': list(execution.cache), 'expression_count': plan['expression_count']})
        if passes[0] != passes[1]:
            raise ValueError('program or observations changed during validation')
    except Exception as error:
        error.resume_cost = copy.deepcopy(budget.cost)
        error.resume_steps = steps[0]
        raise
    return {**passes[1], 'cost': budget.cost, 'expression_steps': steps[0],
            'elapsed_seconds': time.perf_counter() - started, 'model_calls': 0}


def _seal(body, key):
    _key(key)
    return hmac.new(key, SCHEMA.encode() + b'\0' + canonical(body), hashlib.sha256).hexdigest()


def _history(history):
    if type(history) is not list:
        raise ValueError('history must be a list')
    _bounded(history, 8 * 1024 * 1024, 'history')
    return digest(history)


def capture(workspace, program_path, history, *, key, limits=None):
    history_sha = _history(history)
    result = evaluate(workspace, program_path, key=key, limits=limits)
    body = {'schema': SCHEMA, 'program_path': program_path, 'history_sha256': history_sha,
            **{k: result[k] for k in ('source_sha256', 'plan_sha256', 'declared_outputs',
                                    'values', 'value_signatures', 'dependencies', 'facts')}}
    _bounded(body, 1024 * 1024, 'checkpoint body')
    return {'body': body, 'hmac_sha256': _seal(body, key)}, result


def resume(workspace, history, checkpoint, goals, *, key, limits=None):
    _bounded(checkpoint, 1024 * 1024 + 1024, 'checkpoint envelope')
    if type(checkpoint) is not dict or set(checkpoint) != {'body', 'hmac_sha256'}:
        raise ValueError('invalid checkpoint envelope')
    body, seal = checkpoint['body'], checkpoint['hmac_sha256']
    if type(seal) is not str or not hmac.compare_digest(seal, _seal(body, key)):
        raise ValueError('checkpoint authentication failed')
    if body['schema'] != SCHEMA or body['history_sha256'] != _history(history):
        raise ValueError('checkpoint schema or original history binding changed')
    _goals({'outputs': body['declared_outputs']}, goals)
    current = evaluate(workspace, body['program_path'], goals, key=key, limits=limits,
                       expected_source=body['source_sha256'])
    if current['plan_sha256'] != body['plan_sha256']:
        raise ValueError('compiled plan changed; new capture is required')
    previous = set().union(*(set(body['dependencies'][g]) for g in goals))
    now = set(current['facts'])
    added, removed = now - previous, previous - now
    changed = {k for k in now & previous if current['facts'][k] != body['facts'][k]}
    changed_outputs = [g for g in goals if current['value_signatures'][g] != body['value_signatures'][g]]
    return {**current, 'added_dependencies': sorted(added), 'removed_dependencies': sorted(removed),
            'changed_sources': sorted(changed), 'changed_outputs': changed_outputs,
            'unchanged_despite_source_change': [g for g in goals if g not in changed_outputs
                and ((set(current['dependencies'][g]) & (added | changed))
                     or set(body['dependencies'][g]) & removed)],
            'assurance': 'Only selected executable return keys were re-evaluated; other historical claims are not certified.'}
