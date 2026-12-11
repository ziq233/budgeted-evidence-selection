import copy
import random
import types
import unittest
from dataclasses import dataclass, field
from enum import Enum

from .core import capture, validate, UnsupportedError, BindingError
from . import core


class Flag(Enum):
    A = 'a'


@dataclass
class Record:
    name: str
    score: int
    note: str = ''
    flag: Flag = Flag.A


@dataclass
class State:
    rows: dict = field(default_factory=dict)
    limit: int = 2


def search(state, query='a'):
    query = query.lower()
    results = []
    for row in state.rows.values():
        if query in row.name.lower():
            results.append(row)
    return results


def names(state, query):
    return [row.name for row in state.rows.values() if query in row.name]


def top(state):
    candidates = sorted(state.rows.values(), key=lambda row: row.score, reverse=True)
    return [row.name for row in candidates[:state.limit]]


def total(state):
    return sum(row.score for row in state.rows.values() if row.score >= 0)


def negative(state, key):
    return key not in state.rows


def optional(state, key):
    return state.rows.get(key)


def listed(state, offset=0):
    rows = list(state.rows.values())[offset:offset + state.limit]
    return {'rows': rows, 'total': len(list(state.rows.values()))}


def branch(state):
    if state['choice']:
        return state['yes']
    return state['no']


def bool_container(state):
    return state['items'] and 7


def unpacked(state):
    a, b = state['pair']
    return a + b


def for_unpack(state):
    return [a + b for a, b in state['pairs']]


def chained(state):
    return 0 < state['a'] < state['missing']


def any_name(state):
    return any(row.name == 'a' for row in state.rows.values())


def mutate(state):
    state['items'].append(7)
    return 1


def mutate_copy(state):
    local = state['nested'].copy()
    local['items'].append(7)
    return 1


def mutate_loop_target(state):
    for state['x'] in [7]:
        pass
    return 1


def opaque(state):
    return open(state['path']).read()


def set_order(state):
    return list({row.name for row in state.rows.values()})


def typed(state):
    return state['x']


def local_mutation(state):
    result = []
    for i, row in enumerate(state.rows.values()):
        result.append((i, row.name))
    result.reverse()
    return result


SIDE_EFFECTS = []


@dataclass
class OpaqueSpecial:
    value: int = 1

    def __hash__(self):
        SIDE_EFFECTS.append('hash')
        return 1

    def __str__(self):
        SIDE_EFFECTS.append('str')
        return 'opaque'

    def __index__(self):
        SIDE_EFFECTS.append('index')
        return 10


def dynamic_dict_key(state):
    return {state['item']: 1}


def dynamic_dict_comprehension(state):
    return {value: 1 for value in state['items']}


def dynamic_dict_assignment(state):
    local = {}
    local[state['item']] = 1
    return local


def dynamic_dict_constructor(state):
    return dict([(state['item'], 1)])


def nested_percent_format(state):
    return '%s' % (state['item'],)


def custom_round_argument(state):
    return round(1.2, ndigits=state['item'])


def zero_constant(state):
    return 0.0


class CoreTests(unittest.TestCase):
    def state(self):
        return State({'a': Record('alpha', 10, 'first'), 'b': Record('beta', 9, 'second')}, 1)

    def test_native_outputs(self):
        for fn, args in ((search, ('a',)), (names, ('a',)), (top, ()), (total, ()),
                         (negative, ('missing',)), (optional, ('missing',)),
                         (listed, (0,)), (any_name, ()), (local_mutation, ())):
            with self.subTest(fn=fn.__name__):
                state = self.state()
                contract = capture(fn, state, *args)
                self.assertEqual(contract.output, fn(state, *args))
                self.assertTrue(validate(contract, state).unchanged)

    def test_negative_query_new_member(self):
        state = self.state(); contract = capture(search, state, 'zz')
        state.rows['z'] = Record('zz', 0)
        self.assertFalse(validate(contract, state).unchanged)

    def test_membership_absence(self):
        state = self.state(); contract = capture(negative, state, 'z')
        state.rows['a'].note = 'ignored'
        self.assertTrue(validate(contract, state).unchanged)
        state.rows['z'] = Record('z', 1)
        self.assertFalse(validate(contract, state).unchanged)

    def test_nonreturned_competitor(self):
        state = self.state(); contract = capture(top, state)
        state.rows['b'].score = 11
        self.assertFalse(validate(contract, state).unchanged)

    def test_aggregation(self):
        state = self.state(); contract = capture(total, state)
        state.rows['b'].score = 12
        self.assertFalse(validate(contract, state).unchanged)

    def test_irrelevant_field_and_return_subtree(self):
        state = self.state(); selected = capture(search, state, 'alpha'); projected = capture(names, state, 'alpha')
        state.rows['b'].note = 'irrelevant'
        self.assertTrue(validate(selected, state).unchanged)
        state.rows['a'].note = 'returned data'
        self.assertFalse(validate(selected, state).unchanged)
        self.assertTrue(validate(projected, state).unchanged)
        self.assertEqual(selected.output[0].note, 'first')

    def test_order_and_stable_sort_ties(self):
        state = self.state(); state.rows['b'].score = 10
        contract = capture(top, state)
        state.rows = dict(reversed(list(state.rows.items())))
        self.assertFalse(validate(contract, state).unchanged)

    def test_current_branch_only(self):
        state = {'choice': True, 'yes': 1, 'no': 2}
        contract = capture(branch, state); state['no'] = 3
        self.assertTrue(validate(contract, state).unchanged)
        state['choice'] = False
        self.assertFalse(validate(contract, state).unchanged)

    def test_container_truth_and_chained_shortcircuit(self):
        state = {'items': [1]}; contract = capture(bool_container, state)
        state['items'] = []
        self.assertFalse(validate(contract, state).unchanged)
        self.assertFalse(capture(chained, {'a': -1}).output)

    def test_unpacking(self):
        for fn, state, field_name in ((unpacked, {'pair': [1, 2]}, 'pair'),
                                      (for_unpack, {'pairs': [[1, 2]]}, 'pairs')):
            contract = capture(fn, state)
            if field_name == 'pair': state['pair'][0] = 3
            else: state['pairs'][0][0] = 3
            self.assertFalse(validate(contract, state).unchanged)

    def test_source_writes_rejected_before_effect(self):
        for fn, state in ((mutate, {'items': []}), (mutate_copy, {'nested': {'items': []}}),
                          (mutate_loop_target, {'x': 1})):
            original = copy.deepcopy(state)
            with self.assertRaises(UnsupportedError): capture(fn, state)
            self.assertEqual(state, original)

    def test_opaque_and_unstable_set_rejected(self):
        with self.assertRaises(UnsupportedError): capture(opaque, {'path': '/not-read'})
        with self.assertRaises(UnsupportedError): capture(set_order, self.state())

    def test_typed_guards(self):
        for old, new in ((True, 1), (1, 1.0), (-0.0, 0.0)):
            contract = capture(typed, {'x': old})
            self.assertFalse(validate(contract, {'x': new}).unchanged)

    def test_argument_binding(self):
        state = self.state(); contract = capture(search, state, 'alpha')
        self.assertTrue(validate(contract, state, 'alpha').unchanged)
        with self.assertRaises(BindingError): validate(contract, state, 'beta')

    def test_implicit_special_methods_rejected_before_effect(self):
        for fn in (dynamic_dict_key, dynamic_dict_comprehension, dynamic_dict_assignment,
                   dynamic_dict_constructor, nested_percent_format, custom_round_argument):
            SIDE_EFFECTS.clear()
            item = OpaqueSpecial()
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(UnsupportedError):
                    capture(fn, {'item': item, 'items': [item]})
                self.assertEqual(SIDE_EFFECTS, [])

    def test_dict_validation_cache_does_not_cross_snapshots(self):
        state = self.state(); contract = capture(names, state, 'alpha')
        self.assertTrue(validate(contract, state).unchanged)
        state.rows[OpaqueSpecial()] = Record('new', 0)
        SIDE_EFFECTS.clear()
        with self.assertRaises(UnsupportedError): validate(contract, state)
        self.assertEqual(SIDE_EFFECTS, [])
        self.assertIsNone(core._VALIDATION_DICTS.get())
        state.rows = {'a': Record('alpha', 10, 'first'), 'b': Record('beta', 9, 'second')}
        self.assertTrue(validate(contract, state).unchanged)
        self.assertIsNone(core._VALIDATION_DICTS.get())

    def test_dict_validation_cache_does_not_hide_type_change(self):
        state = self.state(); contract = capture(names, state, 'alpha')
        self.assertTrue(validate(contract, state).unchanged)
        state.rows = list(state.rows.values())
        self.assertFalse(validate(contract, state).unchanged)
        self.assertIsNone(core._VALIDATION_DICTS.get())

    def test_source_binding_signed_zero_is_exact(self):
        constants = tuple(-0.0 if type(v) is float and v == 0.0 else v for v in zero_constant.__code__.co_consts)
        modified = types.FunctionType(zero_constant.__code__.replace(co_consts=constants), zero_constant.__globals__)
        self.assertEqual(modified({}).hex(), '-0x0.0p+0')
        with self.assertRaises(UnsupportedError): capture(modified, {})

    def test_randomized_implication(self):
        rng = random.Random(931)
        for fn, args in ((search, ('alpha',)), (names, ('alpha',)), (top, ()), (total, ())):
            for _ in range(100):
                old = self.state(); contract = capture(fn, old, *args)
                new = copy.deepcopy(old)
                field_name = rng.choice(('name', 'score', 'note'))
                row = new.rows[rng.choice(('a', 'b'))]
                setattr(row, field_name, rng.randrange(15) if field_name == 'score' else rng.choice(('alpha', 'z', 'note')))
                if validate(contract, new).unchanged:
                    self.assertEqual(contract.output, fn(new, *args))


if __name__ == '__main__':
    unittest.main()
