"""Regression checks for native class-method literal preservation."""
import unittest
import inspect
from dataclasses import dataclass

from .core import capture, validate, UnsupportedError


def stable_literal(state):
    return 'literal constant for binding regression'


def positive_zero(state):
    return 0.0


@dataclass
class NativeState:
    value: str = 'current'

    def read(self):
        """A method with a genuinely indented docstring.

        Its indentation is part of the executable code object's constants.
        """
        return self.value

    def multiline(self):
        return """first line
        exact indentation belongs to the returned text
            nested indentation also belongs to the returned text
        """ + self.value


class SourceBindingTests(unittest.TestCase):
    def test_behavioral_code_flags_are_bound(self):
        original = stable_literal.__code__
        try:
            stable_literal.__code__ = original.replace(co_flags=original.co_flags | inspect.CO_COROUTINE)
            with self.assertRaises(UnsupportedError):
                capture(stable_literal, {})
        finally:
            stable_literal.__code__ = original

    def test_equal_constant_objects_keep_binding(self):
        original = stable_literal.__code__
        contract = capture(stable_literal, {})
        try:
            copied = tuple(c.encode().decode() if type(c) is str else c for c in original.co_consts)
            stable_literal.__code__ = original.replace(co_consts=copied)
            self.assertTrue(validate(contract, {}).unchanged)
        finally:
            stable_literal.__code__ = original

    def test_signed_zero_code_change_is_rejected(self):
        original = positive_zero.__code__
        try:
            positive_zero.__code__ = original.replace(co_consts=tuple(-0.0 if type(c) is float else c for c in original.co_consts))
            with self.assertRaises(UnsupportedError):
                capture(positive_zero, {})
        finally:
            positive_zero.__code__ = original

    def test_indented_docstring_does_not_reject_native_method(self):
        state = NativeState()
        contract = capture(NativeState.read, state)
        self.assertEqual(contract.output, state.read())
        self.assertTrue(validate(contract, state).unchanged)
        state.value = 'updated'
        self.assertFalse(validate(contract, state).unchanged)

    def test_multiline_return_literal_is_preserved_exactly(self):
        state = NativeState()
        contract = capture(NativeState.multiline, state)
        self.assertEqual(contract.output, state.multiline())
        self.assertIn('\n            nested', contract.output)


if __name__ == '__main__':
    unittest.main()
