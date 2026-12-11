"""Instrument supported *function bodies*, without proxies or task premises.

Inputs must be passive, quiescent snapshots: dict/list/tuple, plain dataclass
fields, and supported immutable leaves. This is not a sandbox, atomic snapshot,
whole decorated-tool contract, or a proof about opaque external code. Unknown
syntax/calls/types fail explicitly. Guards are conservative sufficient
conditions: a failed guard does not imply a changed result. Validation does not
execute the tool. Full serialization of returned subtrees is part of capture.
"""
from __future__ import annotations

import ast
import builtins
import dis
import hashlib
import inspect
import json
import math
import operator
import time
import types
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, field
from enum import Enum


class UnsupportedError(ValueError):
    """The requested body or runtime operation is outside this contract."""


class BindingError(ValueError):
    """Code, constants, or explicit call arguments differ from the capture."""


class ReadChangedError(RuntimeError):
    """A guarded observation changed during capture; no contract is issued."""


_MISSING = object()
# A new dictionary is installed for exactly one validate() call. Strong object
# references prevent id reuse; reset in finally forbids reuse across snapshots.
# The quiescent-snapshot requirement applies throughout that validation call.
_VALIDATION_DICTS = ContextVar('read_contract_validation_dicts', default=None)
_SCALARS = (type(None), bool, int, float, str, bytes)
_BUILTINS = {name: getattr(builtins, name) for name in (
    'len', 'list', 'tuple', 'dict', 'sorted', 'sum', 'min', 'max', 'any', 'all',
    'enumerate', 'range', 'zip', 'reversed', 'abs', 'round', 'str', 'int', 'float',
    'bool', 'isinstance', 'KeyError', 'ValueError', 'TypeError', 'IndexError')}
_STR_METHODS = frozenset(('lower', 'upper', 'casefold', 'strip', 'lstrip', 'rstrip',
    'startswith', 'endswith', 'split', 'rsplit', 'replace', 'join', 'isdigit',
    'isalpha', 'isalnum', 'find', 'rfind', 'count', 'capitalize', 'title'))
_BIN = {name: getattr(operator, op) for name, op in (
    ('Add', 'add'), ('Sub', 'sub'), ('Mult', 'mul'), ('Div', 'truediv'),
    ('FloorDiv', 'floordiv'), ('Mod', 'mod'), ('Pow', 'pow'))}
_CMP = {name: getattr(operator, op) for name, op in (
    ('Eq', 'eq'), ('NotEq', 'ne'), ('Lt', 'lt'), ('LtE', 'le'),
    ('Gt', 'gt'), ('GtE', 'ge'))}


def _typename(value):
    cls = type(value)
    return cls.__module__ + '.' + cls.__qualname__


def _kind(value):
    if type(value) in _SCALARS:
        if type(value) is float and not math.isfinite(value):
            raise UnsupportedError('non-finite float')
        return type(value).__name__
    if type(value) is dict:
        checked = _VALIDATION_DICTS.get()
        if checked is not None and checked.get(id(value), _MISSING) is value:
            return 'dict'
        if any(type(k) not in (str, int, bool, type(None)) for k in value):
            raise UnsupportedError('dict with custom/non-scalar keys')
        if checked is not None:
            checked[id(value)] = value
        return 'dict'
    if type(value) in (list, tuple):
        return type(value).__name__
    if isinstance(value, Enum):
        cls = type(value)
        if cls.__getattribute__ is not object.__getattribute__ or hasattr(cls, '__getattr__'):
            raise UnsupportedError('custom enum attribute access')
        if any(inspect.getattr_static(cls, name) is not inspect.getattr_static(Enum, name)
               for name in ('name', 'value')):
            raise UnsupportedError('custom enum name/value descriptor')
        return 'enum:' + _typename(value)
    if is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        if cls.__getattribute__ is not object.__getattribute__ or hasattr(cls, '__getattr__'):
            raise UnsupportedError('custom dataclass attribute access')
        return 'dataclass:' + _typename(value)
    raise UnsupportedError('unsupported runtime type: ' + _typename(value))


def _field(value, name):
    _kind(value)
    if not is_dataclass(value) or isinstance(value, type):
        raise UnsupportedError('attribute access requires a passive dataclass')
    if name not in {f.name for f in fields(value)}:
        raise UnsupportedError('non-field/property attribute: ' + name)
    descriptor = inspect.getattr_static(type(value), name, _MISSING)
    if descriptor is not _MISSING and hasattr(descriptor, '__get__'):
        # Native slots are inert storage; properties and arbitrary descriptors are not.
        if not isinstance(descriptor, types.MemberDescriptorType):
            raise UnsupportedError('descriptor attribute: ' + name)
    return object.__getattribute__(value, name)


def _encode(value, active=None):
    if value is _MISSING:
        return ['missing']
    kind = _kind(value)
    if type(value) in (type(None), bool, int, str):
        return [kind, value]
    if type(value) is float:
        return [kind, value.hex()]
    if type(value) is bytes:
        return [kind, value.hex()]
    if isinstance(value, Enum):
        return [kind, value.name, _encode(value.value)]
    active = set() if active is None else active
    if id(value) in active:
        raise UnsupportedError('cyclic source or return value')
    active.add(id(value))
    try:
        if type(value) is dict:
            return [kind, [[_encode(k, active), _encode(v, active)] for k, v in value.items()]]
        if type(value) in (list, tuple):
            return [kind, [_encode(v, active) for v in value]]
        return [kind, [[f.name, _encode(_field(value, f.name), active)] for f in fields(value)]]
    finally:
        active.remove(id(value))


def _wire(value):
    return json.dumps(_encode(value), ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def _clone(value):
    kind = _kind(value)
    if type(value) in _SCALARS or isinstance(value, Enum):
        return value
    if type(value) is dict:
        return {_clone(k): _clone(v) for k, v in value.items()}
    if type(value) is list:
        return [_clone(v) for v in value]
    if type(value) is tuple:
        return tuple(_clone(v) for v in value)
    result = object.__new__(type(value))
    for f in fields(value):
        object.__setattr__(result, f.name, _clone(_field(value, f.name)))
    return result


def _key(key):
    if type(key) not in (str, int, bool, type(None)):
        raise UnsupportedError('source keys/indices must be str, int, bool, or None')
    return key


@dataclass(frozen=True)
class Guard:
    path: tuple
    operation: str
    argument: object
    expected: bytes


@dataclass(frozen=True)
class ValidationResult:
    unchanged: bool
    changed_guards: tuple[Guard, ...]
    guards_checked: int
    elapsed_seconds: float


@dataclass(frozen=True)
class ReadContract:
    function_digest: str
    arguments_digest: str
    guards: tuple[Guard, ...]
    serialized_output: bytes
    output: object = field(compare=False, repr=False)
    observations: int = 0
    elapsed_seconds: float = 0.0
    _function: object = field(default=None, compare=False, repr=False)


def _at(state, path):
    current = state
    for kind, key in path:
        if current is _MISSING:
            return _MISSING
        _kind(current)
        try:
            if kind == 'attr':
                current = _field(current, key)
            elif kind == 'key' and type(current) is dict:
                current = current[key]
            elif kind == 'index' and type(current) in (list, tuple):
                current = current[key]
            else:
                return _MISSING
        except (KeyError, IndexError, AttributeError):
            return _MISSING
    return current


def _guard_value(state, path, operation, argument):
    value = _at(state, path)
    if value is _MISSING:
        return _wire(_MISSING)
    kind = _kind(value)
    if operation == 'kind':
        return _wire(kind)
    if operation == 'value':
        return _wire(value)
    if operation == 'member':
        if type(value) is not dict:
            return _wire(_MISSING)
        return _wire(argument in value)
    if operation == 'order':
        if type(value) is dict:
            return _wire(tuple(value.keys()))
        if type(value) in (list, tuple):
            return _wire(len(value))
        return _wire(_MISSING)
    if operation in ('len', 'truth'):
        if type(value) not in (dict, list, tuple, str, bytes):
            return _wire(_MISSING)
        return _wire(len(value) if operation == 'len' else bool(value))
    raise AssertionError('unknown internal guard operation')


class _Trace:
    def __init__(self, state, limit):
        self.state, self.limit = state, limit
        self.origins, self.views, self.holds = {}, {}, []
        self.readonly_arguments = set()
        self.guards, self.observations, self.steps = {}, 0, 0
        self.namespace = None
        self.register(state, ())

    def tick(self):
        self.steps += 1
        if self.steps > self.limit:
            raise UnsupportedError('execution observation/iteration budget exceeded')

    def add(self, path, operation, argument=None):
        self.tick(); self.observations += 1
        expected = _guard_value(self.state, path, operation, argument)
        key = (path, operation, type(argument), argument)
        previous = self.guards.get(key)
        if previous is not None and previous.expected != expected:
            raise ReadChangedError('an observation changed during execution')
        self.guards[key] = Guard(path, operation, argument, expected)

    def register(self, value, path):
        kind = _kind(value)
        if type(value) in (dict, list, tuple) or kind.startswith('dataclass:'):
            self.add(path, 'kind')
            paths = self.origins.setdefault(id(value), [])
            if path not in paths:
                paths.append(path); self.holds.append(value)
        else:
            self.add(path, 'value')
        return value

    def readonly(self, value):
        if type(value) in (dict, list, tuple) or (is_dataclass(value) and not isinstance(value, type)):
            if id(value) in self.readonly_arguments: return
            self.readonly_arguments.add(id(value)); self.holds.append(value)
            children = value.values() if type(value) is dict else (value if type(value) in (list, tuple)
                else [_field(value, f.name) for f in fields(value)])
            for child in children: self.readonly(child)

    def is_source(self, value):
        return id(value) in self.origins or id(value) in self.readonly_arguments

    def full(self, value):
        _wire(value)  # Also rejects opaque values inside local containers.
        for path in self.origins.get(id(value), ()):
            self.add(path, 'value')
            self.attach_tree(value, path)
        if type(value) is dict:
            for v in value.values(): self.full(v)
        elif type(value) in (list, tuple):
            for v in value: self.full(v)
        elif is_dataclass(value) and not isinstance(value, type):
            for f in fields(value): self.full(_field(value, f.name))

    def attach_tree(self, value, path):
        """Keep source aliases tracked even through shallow builtin copies."""
        if type(value) not in (dict, list, tuple) and not is_dataclass(value): return
        paths = self.origins.setdefault(id(value), [])
        if path not in paths:
            paths.append(path); self.holds.append(value)
        if type(value) is dict:
            for key, child in value.items(): self.attach_tree(child, path + (('key', key),))
        elif type(value) in (list, tuple):
            for index, child in enumerate(value): self.attach_tree(child, path + (('index', index),))
        else:
            for f in fields(value): self.attach_tree(_field(value, f.name), path + (('attr', f.name),))

    def unpack(self, value):
        self.full(value)
        return value

    def unpack_iter(self, iterable):
        for value in self.iterate(iterable):
            self.full(value)
            yield value

    def attr(self, obj, name):
        value = _field(obj, name)
        for path in self.origins.get(id(obj), ()):
            self.register(value, path + (('attr', name),))
        return value

    def getitem(self, obj, key):
        _kind(obj)
        if type(obj) not in (dict, list, tuple, str, bytes):
            raise UnsupportedError('subscript on non-builtin container')
        if isinstance(key, slice):
            if type(obj) not in (list, tuple, str, bytes):
                raise UnsupportedError('unsupported slice receiver')
            for bound in (key.start, key.stop, key.step):
                if bound is not None and type(bound) is not int:
                    raise UnsupportedError('slice bounds must be integers')
            result = obj[key]
            if type(obj) in (list, tuple):
                for path in self.origins.get(id(obj), ()):
                    self.add(path, 'len')
                    for index in range(*key.indices(len(obj))):
                        self.register(obj[index], path + (('index', index),))
            return result
        key = _key(key)
        if type(obj) is dict:
            for path in self.origins.get(id(obj), ()):
                self.add(path, 'member', key)
        value = obj[key]
        for path in self.origins.get(id(obj), ()):
            self.register(value, path + ((('key' if type(obj) is dict else 'index'), key),))
        return value

    def setitem(self, obj, key, value):
        if self.is_source(obj):
            raise UnsupportedError('source mutation through subscript')
        if type(obj) not in (dict, list):
            raise UnsupportedError('only local builtin containers may be assigned')
        if type(obj) is dict: _key(key)
        elif type(key) not in (int, bool): raise UnsupportedError('custom local list index')
        obj[key] = value

    def dictkey(self, value):
        return _key(value)

    def truth(self, value):
        _kind(value)
        if isinstance(value, Enum) and any(
            inspect.getattr_static(type(value), method, _MISSING) is not _MISSING
            for method in ('__bool__', '__len__')
        ):
            raise UnsupportedError('custom enum truth protocol')
        if type(value) in (dict, list, tuple, str, bytes):
            for path in self.origins.get(id(value), ()):
                self.add(path, 'truth')
        elif type(value) not in _SCALARS and not isinstance(value, Enum):
            raise UnsupportedError('truth testing non-scalar object')
        return bool(value)

    def testvalue(self, value):
        self.truth(value)
        return value

    def contains(self, container, item):
        _kind(container)
        if type(container) is dict:
            _key(item)
            for path in self.origins.get(id(container), ()):
                self.add(path, 'member', item)
        elif type(container) in (list, tuple):
            self.full(container); self.full(item)
            if any(type(x) not in _SCALARS for x in container) or type(item) not in _SCALARS:
                raise UnsupportedError('membership with user-defined equality')
        elif type(container) not in (str, bytes):
            raise UnsupportedError('unsupported membership receiver')
        return item in container

    def compare(self, operations, thunks):
        left = thunks[0]()
        for operation, thunk in zip(operations, thunks[1:]):
            right = thunk()
            if operation in ('In', 'NotIn'):
                answer = self.contains(right, left)
                if operation == 'NotIn': answer = not answer
            elif operation in ('Is', 'IsNot'):
                if left is not None and right is not None and type(left) is not bool and type(right) is not bool:
                    raise UnsupportedError('identity comparisons except None/bool')
                answer = left is right
                if operation == 'IsNot': answer = not answer
            else:
                self.full(left); self.full(right)
                if type(left) not in _SCALARS or type(right) not in _SCALARS:
                    raise UnsupportedError('comparison invoking non-scalar equality/order')
                answer = _CMP[operation](left, right)
            if not answer: return False
            left = right
        return True

    def binary(self, operation, left, right):
        self.full(left); self.full(right)
        if type(left) not in _SCALARS + (list, tuple) or type(right) not in _SCALARS + (list, tuple):
            raise UnsupportedError('binary operation on custom type')
        if operation == 'Mod' and type(left) in (str, bytes):
            values = right if type(right) is tuple else (right,)
            if any(type(v) not in _SCALARS for v in values):
                raise UnsupportedError('formatting with custom argument')
        return _BIN[operation](left, right)

    def aug(self, operation, left, right):
        if self.is_source(left) and type(left) in (dict, list):
            raise UnsupportedError('source mutation through augmented assignment')
        # Local aliases retain Python's list += identity semantics.
        if operation == 'Add' and type(left) is list:
            left += self.iterate(right)
            return left
        return self.binary(operation, left, right)

    def unary(self, operation, value):
        if type(value) not in (int, float, bool):
            raise UnsupportedError('unary numeric operator requires an exact number')
        return operator.neg(value) if operation == 'USub' else operator.pos(value)

    def formatvalue(self, value):
        self.full(value)
        if type(value) not in _SCALARS:
            raise UnsupportedError('formatting custom object')
        return value

    def iterate(self, obj):
        self.tick()
        if id(obj) in self.views:
            source, mode = self.views[id(obj)]
            for path in self.origins.get(id(source), ()):
                self.add(path, 'order')
            for key in source:
                self.tick(); _key(key)
                if mode == 'keys': yield key
                else:
                    value = self.getitem(source, key)
                    yield value if mode == 'values' else (key, value)
            return
        if isinstance(obj, types.GeneratorType):
            # Only generators created by this instrumented namespace/helpers are admitted.
            if obj.gi_code.co_filename not in ('<read-contract>', __file__):
                raise UnsupportedError('opaque generator')
            for value in obj:
                self.tick(); yield value
            return
        if type(obj) not in (dict, list, tuple, str, bytes, range):
            raise UnsupportedError('iteration over opaque/custom object')
        for path in self.origins.get(id(obj), ()):
            self.add(path, 'order')
        if type(obj) is dict:
            for key in obj:
                self.tick(); _key(key); yield key
        elif type(obj) in (list, tuple):
            for i in range(len(obj)):
                self.tick(); yield self.getitem(obj, i)
        else:
            for value in obj:
                self.tick(); yield value

    def method(self, obj, name, *args, **kwargs):
        self.tick(); _kind(obj)
        if type(obj) is str and name in _STR_METHODS:
            for arg in args: self.full(arg)
            for arg in kwargs.values(): self.full(arg)
            if any(type(v) not in _SCALARS + (list, tuple) for v in (*args, *kwargs.values())):
                raise UnsupportedError('custom argument to str method')
            if any(type(v) in (list, tuple) and any(type(x) not in _SCALARS for x in v) for v in (*args, *kwargs.values())):
                raise UnsupportedError('custom element in str method argument')
            return getattr(obj, name)(*args, **kwargs)
        if type(obj) is dict and name in ('keys', 'values', 'items'):
            if args or kwargs: raise TypeError(name + ' takes no arguments')
            value = getattr(obj, name)()
            self.views[id(value)] = (obj, name); self.holds.append(value)
            return value
        if type(obj) is dict and name == 'get':
            if kwargs or not 1 <= len(args) <= 2: raise TypeError('invalid dict.get arguments')
            key = _key(args[0])
            for path in self.origins.get(id(obj), ()): self.add(path, 'member', key)
            return self.getitem(obj, key) if key in obj else (args[1] if len(args) == 2 else None)
        if type(obj) is list and name in ('append', 'extend', 'insert', 'pop', 'clear', 'reverse', 'sort'):
            if self.is_source(obj): raise UnsupportedError('source mutation through list.' + name)
            if name in ('insert', 'pop') and args and type(args[0]) is not int:
                raise UnsupportedError('custom list index')
            if name == 'extend': return obj.extend(self.iterate(*args, **kwargs))
            if name == 'sort':
                obj[:] = self.call(sorted, obj, *args, **kwargs); return None
            return getattr(obj, name)(*args, **kwargs)
        if type(obj) in (dict, list) and name == 'copy':
            self.full(obj)
            return obj.copy(*args, **kwargs)
        raise UnsupportedError('unsupported method: ' + type(obj).__name__ + '.' + name)

    def call(self, function, *args, **kwargs):
        self.tick()
        if isinstance(function, types.FunctionType) and function.__globals__ is self.namespace:
            return function(*args, **kwargs)
        if not any(function is f for f in _BUILTINS.values()):
            raise UnsupportedError('opaque/external call')
        if function is len:
            if len(args) != 1 or kwargs: raise TypeError('invalid len arguments')
            obj = args[0]; _kind(obj)
            if type(obj) not in (dict, list, tuple, str, bytes): raise UnsupportedError('custom __len__')
            for path in self.origins.get(id(obj), ()): self.add(path, 'len')
            return len(obj)
        if function is bool:
            if not args and not kwargs: return False
            if len(args) != 1 or kwargs: raise TypeError('invalid bool arguments')
            return self.truth(args[0])
        if function in (list, tuple):
            if not args and not kwargs: return function()
            if len(args) != 1 or kwargs: raise TypeError('invalid collection constructor')
            return function(self.iterate(args[0]))
        if function is dict:
            for value in args: self.full(value)
            for value in kwargs.values(): self.full(value)
            if len(args) > 1: raise TypeError('invalid dict arguments')
            if args and type(args[0]) is not dict:
                if type(args[0]) not in (list, tuple): raise UnsupportedError('opaque dict constructor input')
                for entry in args[0]:
                    if type(entry) not in (list, tuple) or len(entry) != 2:
                        raise UnsupportedError('dict constructor requires builtin key/value pairs')
                    _key(entry[0])
            return dict(*args, **kwargs)
        if function in (any, all):
            if len(args) != 1 or kwargs: raise TypeError('invalid any/all arguments')
            return function(self.truth(v) for v in self.iterate(args[0]))
        if function is enumerate:
            if not 1 <= len(args) <= 2 or kwargs: raise TypeError('invalid enumerate arguments')
            start = args[1] if len(args) == 2 else 0
            if type(start) is not int: raise UnsupportedError('custom enumerate start')
            return (pair for pair in enumerate(self.iterate(args[0]), start))
        if function is zip:
            if kwargs: raise UnsupportedError('zip keyword arguments')
            return (pair for pair in zip(*(self.iterate(v) for v in args)))
        if function is reversed:
            if len(args) != 1 or kwargs: raise TypeError('invalid reversed arguments')
            return (v for v in reversed(list(self.iterate(args[0]))))
        if function in (sorted, min, max):
            if not args or (function is sorted and len(args) != 1):
                raise TypeError('invalid ordering/reduction arguments')
            if len(args) > 1 and 'default' in kwargs:
                raise TypeError('default with multiple reduction arguments')
            if 'reverse' in kwargs and type(kwargs['reverse']) is not bool:
                raise UnsupportedError('custom reverse flag')
            values = list(self.iterate(args[0])) if len(args) == 1 else list(args)
            key = kwargs.get('key')
            if key is not None and not (isinstance(key, types.FunctionType) and key.__globals__ is self.namespace):
                raise UnsupportedError('opaque sort/reduction key')
            def checked(value):
                result = key(value) if key is not None else value
                if type(result) not in _SCALARS + (tuple,): raise UnsupportedError('custom ordering key')
                self.full(result)
                if type(result) is tuple and any(type(v) not in _SCALARS for v in result):
                    raise UnsupportedError('custom tuple ordering key')
                return result
            options = dict(kwargs); options['key'] = checked
            return function(values, **options)
        if function is sum:
            if not 1 <= len(args) <= 2 or kwargs: raise TypeError('invalid sum arguments')
            start = args[1] if len(args) == 2 else 0
            if type(start) not in (int, float): raise UnsupportedError('non-numeric sum start')
            def numbers():
                for value in self.iterate(args[0]):
                    if type(value) not in (int, float, bool): raise UnsupportedError('non-numeric sum item')
                    yield value
            return sum(numbers(), start)
        if function is isinstance:
            if len(args) != 2 or kwargs or not any(args[1] is t for t in (dict, list, tuple, str, int, float, bool)):
                raise UnsupportedError('isinstance only supports builtin scalar/container classes')
            _kind(args[0]); return isinstance(*args)
        for value in args: self.full(value)
        for value in kwargs.values(): self.full(value)
        if function in (str, int, float, abs, round) and any(type(v) not in _SCALARS for v in (*args, *kwargs.values())):
            raise UnsupportedError('custom scalar conversion')
        if function is range and any(type(v) is not int for v in args):
            raise UnsupportedError('custom range argument')
        return function(*args, **kwargs)

    def returned(self, value):
        self.full(value)
        if type(value) is dict:
            for k, v in value.items(): self.returned(k); self.returned(v)
        elif type(value) in (list, tuple):
            for v in value: self.returned(v)
        elif is_dataclass(value) and not isinstance(value, type):
            for f in fields(value): self.returned(_field(value, f.name))
        return value


def _helper(name, *arguments, keywords=()):
    return ast.Call(ast.Attribute(ast.Name('_rc_trace', ast.Load()), name, ast.Load()), list(arguments), list(keywords))


def _lambda(body):
    return ast.Lambda(ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body)


class _Instrument(ast.NodeTransformer):
    def visit_Dict(self, node):
        node.keys = [_helper('dictkey', self.visit(key)) for key in node.keys]
        node.values = [self.visit(value) for value in node.values]
        return node

    def visit_DictComp(self, node):
        node.key = _helper('dictkey', self.visit(node.key))
        node.value = self.visit(node.value)
        node.generators = [self.visit(g) for g in node.generators]
        return node

    def visit_Attribute(self, node):
        if not isinstance(node.ctx, ast.Load): raise UnsupportedError('attribute assignment/deletion')
        if node.attr.startswith('__'): raise UnsupportedError('dunder attribute access')
        return ast.copy_location(_helper('attr', self.visit(node.value), ast.Constant(node.attr)), node)

    def visit_Subscript(self, node):
        if not isinstance(node.ctx, ast.Load): raise UnsupportedError('unsupported subscript assignment context')
        if isinstance(node.slice, ast.Slice):
            key = ast.Call(ast.Name('_rc_slice', ast.Load()),
                           [self.visit(x) if x else ast.Constant(None) for x in (node.slice.lower, node.slice.upper, node.slice.step)], [])
        else: key = self.visit(node.slice)
        return ast.copy_location(_helper('getitem', self.visit(node.value), key), node)

    def visit_Call(self, node):
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            raise UnsupportedError('star-expanded calls')
        arguments = [self.visit(a) for a in node.args]
        keywords = [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords]
        if isinstance(node.func, ast.Attribute):
            if node.func.attr.startswith('__'): raise UnsupportedError('dunder method call')
            return ast.copy_location(_helper('method', self.visit(node.func.value), ast.Constant(node.func.attr), *arguments, keywords=keywords), node)
        return ast.copy_location(_helper('call', self.visit(node.func), *arguments, keywords=keywords), node)

    def visit_Assign(self, node):
        value = self.visit(node.value)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            if isinstance(target.slice, ast.Slice): raise UnsupportedError('slice assignment')
            # Assignment evaluates RHS before the subscript receiver/key.
            temporary = ast.Assign([ast.Name('_rc_assignment', ast.Store())], value)
            effect = ast.Expr(_helper('setitem', self.visit(target.value), self.visit(target.slice), ast.Name('_rc_assignment', ast.Load())))
            return [ast.copy_location(temporary, node), ast.copy_location(effect, node)]
        if any(not isinstance(n, (ast.Name, ast.Tuple, ast.List, ast.Store)) for target in node.targets for n in ast.walk(target)):
            raise UnsupportedError('unsupported assignment target')
        if any(isinstance(target, (ast.Tuple, ast.List)) for target in node.targets):
            value = _helper('unpack', value)
        return ast.copy_location(ast.Assign(node.targets, value), node)

    def visit_AnnAssign(self, node):
        if node.value is None: raise UnsupportedError('annotation-only local declaration')
        return self.visit_Assign(ast.copy_location(ast.Assign([node.target], node.value), node))

    def visit_AugAssign(self, node):
        if not isinstance(node.target, ast.Name) or type(node.op).__name__ not in _BIN:
            raise UnsupportedError('unsupported augmented assignment')
        return ast.copy_location(ast.Assign([node.target], _helper('aug', ast.Constant(type(node.op).__name__),
            ast.Name(node.target.id, ast.Load()), self.visit(node.value))), node)

    def visit_Compare(self, node):
        return ast.copy_location(_helper('compare', ast.Tuple([ast.Constant(type(o).__name__) for o in node.ops], ast.Load()),
            ast.Tuple([_lambda(self.visit(v)) for v in [node.left] + node.comparators], ast.Load())), node)

    def visit_BinOp(self, node):
        if type(node.op).__name__ not in _BIN: raise UnsupportedError('unsupported binary operator')
        return ast.copy_location(_helper('binary', ast.Constant(type(node.op).__name__), self.visit(node.left), self.visit(node.right)), node)

    def visit_BoolOp(self, node):
        return ast.copy_location(ast.BoolOp(node.op, [_helper('testvalue', self.visit(v)) for v in node.values[:-1]] + [self.visit(node.values[-1])]), node)

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.Not): return ast.copy_location(ast.UnaryOp(node.op, _helper('truth', self.visit(node.operand))), node)
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            return ast.copy_location(_helper('unary', ast.Constant(type(node.op).__name__), self.visit(node.operand)), node)
        raise UnsupportedError('unsupported unary operator')

    def visit_If(self, node):
        node.test = _helper('truth', self.visit(node.test))
        node.body = self._statements(node.body); node.orelse = self._statements(node.orelse)
        return node

    visit_While = visit_If

    def visit_Assert(self, node):
        node.test = _helper('truth', self.visit(node.test))
        if node.msg: node.msg = self.visit(node.msg)
        return node

    def visit_IfExp(self, node):
        return ast.copy_location(ast.IfExp(_helper('truth', self.visit(node.test)), self.visit(node.body), self.visit(node.orelse)), node)

    def _statements(self, values):
        output = []
        for value in values:
            result = self.visit(value)
            output.extend(result if isinstance(result, list) else [result])
        return output

    def visit_For(self, node):
        self._target(node.target)
        node.iter = _helper('iterate', self.visit(node.iter))
        if isinstance(node.target, (ast.Tuple, ast.List)): node.iter = _helper('unpack_iter', node.iter)
        node.body = self._statements(node.body); node.orelse = self._statements(node.orelse)
        return node

    def visit_comprehension(self, node):
        if node.is_async: raise UnsupportedError('async comprehension')
        self._target(node.target)
        node.iter = _helper('iterate', self.visit(node.iter))
        if isinstance(node.target, (ast.Tuple, ast.List)): node.iter = _helper('unpack_iter', node.iter)
        node.ifs = [_helper('truth', self.visit(v)) for v in node.ifs]
        return node

    def _target(self, target):
        if any(not isinstance(n, (ast.Name, ast.Tuple, ast.List, ast.Store)) for n in ast.walk(target)):
            raise UnsupportedError('iteration target must contain only local names')

    def visit_FormattedValue(self, node):
        node.value = _helper('formatvalue', self.visit(node.value))
        if node.format_spec: node.format_spec = self.visit(node.format_spec)
        return node

    def visit_Return(self, node):
        return ast.copy_location(ast.Return(_helper('returned', self.visit(node.value) if node.value else ast.Constant(None))), node)


_FORBIDDEN = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With,
    ast.AsyncWith, ast.AsyncFunctionDef, ast.AsyncFor, ast.Await, ast.Yield,
    ast.YieldFrom, ast.ClassDef, ast.Try, ast.Delete, ast.NamedExpr, ast.Set,
    ast.SetComp, ast.Match, ast.Starred)


def _semantic_code(code):
    """Compare executable instructions, excluding source-location metadata."""
    def constant(value):
        if isinstance(value, types.CodeType): return _semantic_code(value)
        if type(value) in (tuple, frozenset):
            items = tuple(constant(v) for v in value)
            if type(value) is frozenset:
                items = tuple(sorted(items, key=_wire))
            return (type(value).__name__, items)
        if type(value) not in _SCALARS + (complex, type(Ellipsis)):
            raise UnsupportedError('custom executable code constant')
        if type(value) is complex:
            return ('complex', value.real.hex(), value.imag.hex())
        if value is Ellipsis:
            return ('ellipsis',)
        return (type(value).__name__, value)
    behavioral_flags = (inspect.CO_OPTIMIZED | inspect.CO_NEWLOCALS |
        inspect.CO_VARARGS | inspect.CO_VARKEYWORDS | inspect.CO_GENERATOR |
        inspect.CO_COROUTINE | inspect.CO_ITERABLE_COROUTINE | inspect.CO_ASYNC_GENERATOR)
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
        code.co_nlocals, code.co_stacksize, code.co_code, code.co_names,
        code.co_varnames, code.co_freevars, code.co_cellvars,
        tuple(constant(v) for v in code.co_consts), code.co_exceptiontable,
        code.co_flags & behavioral_flags)


def _prepare(function):
    function = inspect.unwrap(function)
    if not isinstance(function, types.FunctionType):
        raise UnsupportedError('pass an unbound Python function body')
    if function.__closure__: raise UnsupportedError('closures/free variables are unsupported')
    try: source = inspect.getsource(function)
    except (OSError, TypeError) as exc: raise UnsupportedError('function source is unavailable') from exc
    # Dedenting source also alters indentation *inside* multiline string
    # literals, including method docstrings. Parse indented methods inside a
    # harmless AST wrapper instead; the wrapper is never executed.
    if source.startswith((' ', '\t')):
        wrapped = ast.parse('if True:\n' + source)
        tree = ast.Module(body=wrapped.body[0].body, type_ignores=[])
    else:
        tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise UnsupportedError('source must contain one function definition')
    definition = tree.body[0]
    definition.decorator_list = []; definition.returns = None
    for arg in definition.args.posonlyargs + definition.args.args + definition.args.kwonlyargs:
        arg.annotation = None
    if definition.args.vararg: definition.args.vararg.annotation = None
    if definition.args.kwarg: definition.args.kwarg.annotation = None
    # Bind defaults with inspect.signature, never evaluate their source expressions.
    definition.args.defaults = []; definition.args.kw_defaults = [None] * len(definition.args.kwonlyargs)
    nodes = list(ast.walk(definition))
    for node in nodes:
        if isinstance(node, _FORBIDDEN): raise UnsupportedError('unsupported syntax: ' + type(node).__name__)
        if isinstance(node, ast.Dict) and any(key is None for key in node.keys):
            raise UnsupportedError('dictionary unpacking')
        if isinstance(node, ast.FunctionDef) and node is not definition: raise UnsupportedError('nested function definition')
        if isinstance(node, ast.Name) and node.id.startswith('_rc_'): raise UnsupportedError('reserved instrumentation name')
        if isinstance(node, ast.arg) and node.arg.startswith('_rc_'): raise UnsupportedError('reserved instrumentation argument')
    source_code = compile(ast.fix_missing_locations(ast.Module([definition], type_ignores=[])),
                          '<source-binding>', 'exec', dont_inherit=True)
    body_codes = [v for v in source_code.co_consts if isinstance(v, types.CodeType)]
    if len(body_codes) != 1 or _wire(_semantic_code(body_codes[0])) != _wire(_semantic_code(function.__code__)):
        raise UnsupportedError('inspected source does not match executable function code')
    def global_names(code):
        found = {i.argval for i in dis.get_instructions(code) if i.opname in ('LOAD_GLOBAL', 'LOAD_NAME')}
        for child in code.co_consts:
            if isinstance(child, types.CodeType): found.update(global_names(child))
        return found
    constants = {}
    for name in global_names(function.__code__):
        if name in _BUILTINS:
            if name in function.__globals__ and function.__globals__[name] is not _BUILTINS[name]:
                raise UnsupportedError('shadowed builtin: ' + name)
            if name not in function.__globals__ and function.__builtins__.get(name, _MISSING) is not _BUILTINS[name]:
                raise UnsupportedError('custom builtin namespace: ' + name)
            continue
        value = function.__globals__.get(name, _MISSING)
        if type(value) not in _SCALARS:
            raise UnsupportedError('unknown external/global dependency: ' + name)
        constants[name] = value
    signature = inspect.signature(function, follow_wrapped=False)
    parameters = list(signature.parameters)
    if not parameters: raise UnsupportedError('first parameter must be the state snapshot')
    defaults = {k: p.default for k, p in signature.parameters.items() if p.default is not inspect.Parameter.empty}
    # marshal is a storage format, not a canonical content fingerprint: its
    # reference/interning encoding can change without executable semantics.
    digest = hashlib.sha256(_wire((source, _semantic_code(function.__code__), defaults, constants))).hexdigest()
    return function, definition, signature, parameters[0], constants, digest


def _bound(signature, state_name, state, args, kwargs):
    bound = signature.bind(state, *args, **kwargs); bound.apply_defaults()
    parameters = {k: v for k, v in bound.arguments.items() if k != state_name}
    digest = hashlib.sha256(_wire(parameters)).hexdigest()
    return bound, digest


def capture(function, state, *args, max_steps=100000, **kwargs):
    """Execute one supported body, returning an immutable guard list and output.

    ``output`` is a detached native-value copy; ``serialized_output`` is the
    immutable authoritative result. No application-specific dependency list is
    supplied. Decorators are deliberately excluded, not silently simulated.
    """
    start = time.perf_counter()
    function, definition, signature, state_name, constants, digest = _prepare(function)
    bound, arguments_digest = _bound(signature, state_name, state, args, kwargs)
    if type(max_steps) is not int or max_steps <= 0: raise ValueError('max_steps must be positive')
    trace = _Trace(state, max_steps)
    for name, value in bound.arguments.items():
        if name != state_name: trace.readonly(value)
    definition.body = _Instrument()._statements(definition.body)
    module = ast.fix_missing_locations(ast.Module([definition], type_ignores=[]))
    namespace = {'__builtins__': {}, **_BUILTINS, **constants, '_rc_trace': trace, '_rc_slice': slice}
    trace.namespace = namespace
    exec(compile(module, '<read-contract>', 'exec'), namespace)
    output = namespace[definition.name](*bound.args, **bound.kwargs)
    trace.returned(output)
    contract = ReadContract(digest, arguments_digest, tuple(trace.guards.values()), _wire(output),
        _clone(output), trace.observations, time.perf_counter() - start, function)
    if not validate(contract, state).unchanged:
        raise ReadChangedError('guarded observations changed before capture completed')
    return contract


def validate(contract, state, *args, **kwargs):
    """Check captured guards without tool execution; optional args must match.

    Without args/kwargs this validates the captured argument binding. Supplying
    arguments checks their exact binding too. An unavailable guard path counts
    as changed; unknown runtime operations/types raise rather than certify.
    """
    start = time.perf_counter()
    if not isinstance(contract, ReadContract): raise TypeError('expected ReadContract')
    scope = _VALIDATION_DICTS.set({})
    try:
        _, _, signature, state_name, _, digest = _prepare(contract._function)
        if digest != contract.function_digest: raise BindingError('function/default/global binding changed')
        if args or kwargs:
            _, arguments_digest = _bound(signature, state_name, state, args, kwargs)
            if arguments_digest != contract.arguments_digest: raise BindingError('call arguments changed')
        changed = tuple(g for g in contract.guards
            if _guard_value(state, g.path, g.operation, g.argument) != g.expected)
        return ValidationResult(not changed, changed, len(contract.guards), time.perf_counter() - start)
    finally:
        _VALIDATION_DICTS.reset(scope)
