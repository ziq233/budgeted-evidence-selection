"""Independent adversarial checks against ordinary Python execution.

Unsupported programs may be rejected. Accepted programs must preserve the
original result, and an unsupported operation must not first mutate the source
or execute a foreign descriptor/protocol hook.
"""
from __future__ import annotations

import copy
import builtins
from dataclasses import dataclass
from enum import Enum
import types
import unittest

from .core import BindingError, UnsupportedError, capture, validate


GLOBAL_FACTOR = 2
FOREIGN_CALLS = []


def leaf(state):
    return state["value"]


def defaulted(state, factor=2):
    return state["value"] * factor


def keyword_defaulted(state, *, factor=2):
    return state["value"] * factor


def global_factor(state):
    return state["value"] * GLOBAL_FACTOR


def foreign_helper(value):
    return value + 1


def helper_call(state):
    return foreign_helper(state["value"])


def returned_subtree(state):
    return {"selection": [state["rows"][0]]}


def first_mapping_item(state):
    for key in state["rows"]:
        return key
    return None


def tied_sort(state):
    rows = sorted(state["rows"], key=lambda row: row["score"])
    return [row["id"] for row in rows]


def missing_lookup(state):
    return state["options"].get("enabled", False)


def matching_rows(state):
    return [row["id"] for row in state["rows"] if row["active"]]


def nested_read(state):
    return state["left"]["value"]


def identity_observation(state):
    return state["left"] is state["right"]


def class_field(state):
    return state.value


def property_read(state):
    return state.computed


def append_source(state):
    state["rows"].append(7)
    return None


def shallow_copy_write(state):
    local = state["rows"].copy()
    local[0].append(7)
    return None


def dict_copy_write(state):
    local = dict(state["rows"])
    local["child"].append(7)
    return None


def concatenation_write(state):
    local = state["rows"] + []
    local[0].append(7)
    return None


def loop_target_write(state):
    for state["value"] in [7]:
        pass
    return None


def comprehension_target_write(state):
    return [0 for state["value"] in [7]]


def joined_foreign_iter(state):
    return ",".join(state["parts"])


def foreign_range_index(state):
    return list(range(state["count"]))


def foreign_local_insert_index(state):
    result = []
    result.insert(state["index"], "x")
    return result


def unary_plus(state):
    return +state["value"]


def unary_minus(state):
    return -state["value"]


def scoped_builtin(state):
    values = [len for len in state["values"]]
    return len(values)


def literal_constant(state):
    return 101


def short_circuit(state):
    return state["ok"] or state["missing"]


def chained_compare(state):
    return 2 < state["value"] < state["missing"]


def local_collection(state):
    result = []
    for row in state["rows"]:
        result.append(row["value"] * 2)
    return result


def direct_unpack(state):
    first, second = state["rows"]
    return first


def nested_loop_unpack(state):
    result = []
    for first, second in state["rows"]:
        result.append(first)
    return result


def starred_list(state):
    return [*state["rows"]]


def starred_tuple(state):
    return (*state["rows"],)


def expanded_dict(state):
    return {**state["rows"]}


def asserted_truth(state):
    assert state["rows"]
    return 1


def source_argument_write(state, rows):
    rows.append(7)
    return rows


def builtin_length(state):
    return len(state["rows"])


def foreign_dict_constructor(state):
    return dict(state["pairs"])


def foreign_keyword_string(state):
    return str(object=state["value"])


def foreign_keyword_round(state):
    return round(1.25, ndigits=state["index"])


def enum_truth(state):
    return bool(state["value"])


def foreign_dict_literal_key(state):
    return {state["key"]: 1}


@dataclass
class Passive:
    value: int = 1


@dataclass
class WithProperty:
    value: int = 1

    @property
    def computed(self):
        FOREIGN_CALLS.append("property")
        return self.value


@dataclass
class ForeignIterable:
    value: str = "x"

    def __iter__(self):
        FOREIGN_CALLS.append("iter")
        return iter((self.value,))


@dataclass
class ForeignIndex:
    value: int = 1

    def __index__(self):
        FOREIGN_CALLS.append("index")
        return self.value


class ForeignEnum(Enum):
    ITEM = 1

    @property
    def name(self):
        FOREIGN_CALLS.append("enum-name")
        return "item"


class ForeignBooleanEnum(Enum):
    ITEM = 1

    def __bool__(self):
        FOREIGN_CALLS.append("enum-bool")
        return False


@dataclass
class ForeignPairs:
    value: int = 1

    def __iter__(self):
        FOREIGN_CALLS.append("dict-iter")
        return iter((("x", self.value),))


@dataclass
class ForeignString:
    value: int = 1

    def __str__(self):
        FOREIGN_CALLS.append("str")
        return "value"


@dataclass(frozen=True)
class ForeignHash:
    value: int = 1

    def __hash__(self):
        FOREIGN_CALLS.append("hash")
        return self.value


class SoundnessTests(unittest.TestCase):
    def setUp(self):
        FOREIGN_CALLS.clear()

    def assert_changed_or_rejected(self, function, state, mutated):
        self.assertNotEqual(repr(function(state)), repr(function(mutated)))
        try:
            contract = capture(function, state)
        except UnsupportedError:
            return
        try:
            result = validate(contract, mutated)
        except (UnsupportedError, BindingError):
            return
        self.assertFalse(result.unchanged, "changed original result was certified unchanged")

    def assert_binding_rejected(self, contract, state):
        try:
            result = validate(contract, state)
        except (UnsupportedError, BindingError):
            return
        self.assertFalse(result.unchanged, "changed code/argument binding was certified")

    def assert_source_write_rejected(self, function, state):
        before = copy.deepcopy(state)
        try:
            with self.assertRaises(UnsupportedError):
                capture(function, state)
        finally:
            self.assertEqual(state, before, "rejection happened after a source mutation")

    def assert_foreign_hook_rejected(self, function, state):
        try:
            with self.assertRaises(UnsupportedError):
                capture(function, state)
        finally:
            self.assertEqual(FOREIGN_CALLS, [], "foreign protocol ran before rejection")

    def assert_original_semantics_or_rejected(self, function, state):
        try:
            expected = function(copy.deepcopy(state))
            original_error = None
        except Exception as error:
            original_error = type(error)
        try:
            contract = capture(function, copy.deepcopy(state))
        except UnsupportedError:
            return
        except Exception as error:
            self.assertIs(type(error), original_error)
            return
        self.assertIsNone(original_error, "capture accepted an originally failing program")
        self.assertEqual(repr(contract.output), repr(expected))
        self.assertIs(type(contract.output), type(expected))

    def test_basic_acceptance_and_unobserved_field(self):
        contract = capture(leaf, {"value": 3, "unused": 1})
        self.assertEqual(contract.output, 3)
        self.assertTrue(validate(contract, {"value": 3, "unused": 2}).unchanged)

    def test_positional_default_rebinding(self):
        previous = defaulted.__defaults__
        try:
            contract = capture(defaulted, {"value": 3})
            defaulted.__defaults__ = (7,)
            self.assert_binding_rejected(contract, {"value": 3})
        finally:
            defaulted.__defaults__ = previous

    def test_keyword_default_rebinding(self):
        previous = keyword_defaulted.__kwdefaults__
        try:
            contract = capture(keyword_defaulted, {"value": 3})
            keyword_defaulted.__kwdefaults__ = {"factor": 7}
            self.assert_binding_rejected(contract, {"value": 3})
        finally:
            keyword_defaulted.__kwdefaults__ = previous

    def test_global_constant_rebinding(self):
        global GLOBAL_FACTOR
        previous = GLOBAL_FACTOR
        try:
            contract = capture(global_factor, {"value": 3})
            GLOBAL_FACTOR = 7
            self.assert_binding_rejected(contract, {"value": 3})
        finally:
            GLOBAL_FACTOR = previous

    def test_external_helper_is_not_silently_trusted(self):
        with self.assertRaises(UnsupportedError):
            capture(helper_call, {"value": 3})

    def test_returned_subtree_is_fully_observed(self):
        self.assert_changed_or_rejected(returned_subtree,
            {"rows": [{"id": "a", "details": {"phone": "111"}}]},
            {"rows": [{"id": "a", "details": {"phone": "222"}}]})

    def test_output_is_detached(self):
        state = {"rows": [{"id": "a", "details": {"phone": "111"}}]}
        contract = capture(returned_subtree, state)
        state["rows"][0]["details"]["phone"] = "222"
        self.assertEqual(contract.output["selection"][0]["details"]["phone"], "111")

    def test_mapping_insertion_order(self):
        self.assert_changed_or_rejected(first_mapping_item,
            {"rows": {"a": 1, "b": 2}}, {"rows": {"b": 2, "a": 1}})

    def test_stable_sort_tie_order(self):
        a, b = {"id": "a", "score": 1}, {"id": "b", "score": 1}
        self.assert_changed_or_rejected(tied_sort, {"rows": [a, b]}, {"rows": [b, a]})

    def test_absent_key_becomes_present(self):
        self.assert_changed_or_rejected(missing_lookup,
            {"options": {}}, {"options": {"enabled": True}})

    def test_non_matching_row_becomes_matching(self):
        self.assert_changed_or_rejected(matching_rows,
            {"rows": [{"id": "a", "active": False}]},
            {"rows": [{"id": "a", "active": True}]})

    def test_new_member_enters_empty_result(self):
        self.assert_changed_or_rejected(matching_rows, {"rows": []},
            {"rows": [{"id": "a", "active": True}]})

    def test_alias_path_replacement(self):
        shared = {"value": 1}
        self.assert_changed_or_rejected(nested_read,
            {"left": shared, "right": shared},
            {"left": {"value": 2}, "right": shared})

    def test_identity_observation_rejected_or_guarded(self):
        shared = {"value": 1}
        self.assert_changed_or_rejected(identity_observation,
            {"left": shared, "right": shared},
            {"left": {"value": 1}, "right": {"value": 1}})

    def test_passive_class_field(self):
        self.assert_changed_or_rejected(class_field, Passive(1), Passive(2))

    def test_property_rejected_before_getter(self):
        self.assert_foreign_hook_rejected(property_read, WithProperty())

    def test_direct_source_mutation_rejected_before_write(self):
        self.assert_source_write_rejected(append_source, {"rows": []})

    def test_shallow_copy_alias_cannot_mutate_source(self):
        self.assert_source_write_rejected(shallow_copy_write, {"rows": [[]]})

    def test_dict_constructor_alias_cannot_mutate_source(self):
        self.assert_source_write_rejected(dict_copy_write, {"rows": {"child": []}})

    def test_concatenated_alias_cannot_mutate_source(self):
        self.assert_source_write_rejected(concatenation_write, {"rows": [[]]})

    def test_for_target_cannot_mutate_source(self):
        self.assert_source_write_rejected(loop_target_write, {"value": 1})

    def test_comprehension_target_cannot_mutate_source(self):
        self.assert_source_write_rejected(comprehension_target_write, {"value": 1})

    def test_native_join_does_not_execute_foreign_iterator(self):
        self.assert_foreign_hook_rejected(joined_foreign_iter, {"parts": ForeignIterable()})

    def test_native_range_does_not_execute_foreign_index(self):
        self.assert_foreign_hook_rejected(foreign_range_index, {"count": ForeignIndex()})

    def test_native_insert_does_not_execute_foreign_index(self):
        self.assert_foreign_hook_rejected(foreign_local_insert_index, {"index": ForeignIndex()})

    def test_unary_plus_preserves_type_error(self):
        self.assert_original_semantics_or_rejected(unary_plus, {"value": "text"})

    def test_unary_minus_preserves_type_error(self):
        self.assert_original_semantics_or_rejected(unary_minus, {"value": [1, 2]})

    def test_comprehension_scope_does_not_hide_builtin_override(self):
        namespace = dict(scoped_builtin.__globals__, len=lambda values: 987)
        function = types.FunctionType(scoped_builtin.__code__, namespace)
        self.assert_original_semantics_or_rejected(function, {"values": [1, 2]})

    def test_runtime_code_cannot_disagree_with_inspected_source(self):
        code = literal_constant.__code__
        changed = code.replace(co_consts=tuple(202 if x == 101 else x for x in code.co_consts))
        function = types.FunctionType(changed, literal_constant.__globals__)
        self.assert_original_semantics_or_rejected(function, {})

    def test_type_sensitive_leaf_values(self):
        for old, new in [(True, 1), (1, 1.0), (0.0, -0.0)]:
            with self.subTest(old=repr(old), new=repr(new)):
                self.assert_changed_or_rejected(leaf, {"value": old}, {"value": new})

    def test_short_circuit_does_not_read_missing_branch(self):
        self.assertEqual(capture(short_circuit, {"ok": True}).output, True)

    def test_chained_comparison_does_not_read_missing_branch(self):
        self.assertEqual(capture(chained_compare, {"value": 1}).output, False)

    def test_local_mutation_remains_usable(self):
        state = {"rows": [{"value": 2}, {"value": 3}]}
        self.assertEqual(capture(local_collection, state).output, local_collection(state))

    def test_direct_unpack_observes_elements(self):
        self.assert_changed_or_rejected(direct_unpack,
            {"rows": [1, 2]}, {"rows": [7, 2]})

    def test_nested_loop_unpack_observes_elements(self):
        self.assert_changed_or_rejected(nested_loop_unpack,
            {"rows": [[1, 2]]}, {"rows": [[7, 2]]})

    def test_starred_list_observes_elements(self):
        self.assert_changed_or_rejected(starred_list,
            {"rows": [1, 2]}, {"rows": [7, 2]})

    def test_starred_tuple_observes_elements(self):
        self.assert_changed_or_rejected(starred_tuple,
            {"rows": [1, 2]}, {"rows": [7, 2]})

    def test_expanded_dict_observes_members_and_values(self):
        for changed in [{"a": 7}, {"b": 1}]:
            with self.subTest(changed=changed):
                self.assert_changed_or_rejected(expanded_dict,
                    {"rows": {"a": 1}}, {"rows": changed})

    def test_assert_truth_cannot_certify_new_exception(self):
        try:
            contract = capture(asserted_truth, {"rows": [1]})
        except UnsupportedError:
            return
        with self.assertRaises(AssertionError):
            asserted_truth({"rows": []})
        try:
            result = validate(contract, {"rows": []})
        except (UnsupportedError, BindingError):
            return
        self.assertFalse(result.unchanged)

    def test_mutable_argument_is_not_modified(self):
        rows = []
        try:
            with self.assertRaises(UnsupportedError):
                capture(source_argument_write, {}, rows)
        finally:
            self.assertEqual(rows, [], "capture mutated a caller-supplied argument")

    def test_enum_override_does_not_run_during_encoding(self):
        self.assert_foreign_hook_rejected(leaf, {"value": ForeignEnum.ITEM})

    def test_actual_builtin_namespace_must_match_instrumented_namespace(self):
        namespace = dict(builtin_length.__globals__)
        namespace["__builtins__"] = dict(vars(builtins), len=lambda values: 987)
        function = types.FunctionType(builtin_length.__code__, namespace)
        self.assert_original_semantics_or_rejected(function, {"rows": [1, 2]})

    def test_dict_constructor_does_not_execute_foreign_iterator(self):
        self.assert_foreign_hook_rejected(foreign_dict_constructor, {"pairs": ForeignPairs()})

    def test_keyword_str_does_not_execute_foreign_conversion(self):
        self.assert_foreign_hook_rejected(foreign_keyword_string, {"value": ForeignString()})

    def test_keyword_round_does_not_execute_foreign_index(self):
        self.assert_foreign_hook_rejected(foreign_keyword_round, {"index": ForeignIndex()})

    def test_enum_truth_does_not_execute_foreign_boolean(self):
        self.assert_foreign_hook_rejected(enum_truth, {"value": ForeignBooleanEnum.ITEM})

    def test_dict_literal_does_not_execute_foreign_hash(self):
        self.assert_foreign_hook_rejected(foreign_dict_literal_key, {"key": ForeignHash()})


if __name__ == "__main__":
    unittest.main()
