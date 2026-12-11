import unittest

from .fixtures import cases
from .structure import SelectionError, Structure


class SelectorTests(unittest.TestCase):
    def test_supported_edits_against_hand_specified_spans(self):
        for case in cases():
            if case["category"] != "supported":
                continue
            with self.subTest(case=case["name"]):
                anchor = Structure(case["before"]).capture(*case["old_span"])
                expected = case["expected_span"]
                expected_text = "".join(case["after"].splitlines(keepends=True)[expected[0]-1:expected[1]])
                for method in ["flat", "tree"]:
                    actual = Structure(case["after"]).select(anchor, method)
                    self.assertEqual((actual.start, actual.end), tuple(expected))
                    self.assertEqual(actual.text, expected_text)

    def test_boundaries_raise_explicitly(self):
        for case in cases():
            if case["category"] == "supported":
                continue
            for method in ["flat", "tree"]:
                with self.subTest(case=case["name"], method=method):
                    with self.assertRaises((SelectionError, SyntaxError)):
                        anchor = Structure(case["before"]).capture(*case["old_span"])
                        Structure(case["after"]).select(anchor, method)

    def test_duplicate_ancestor_is_ambiguous_even_when_child_unique(self):
        old = Structure("class A:\n    def target(self):\n        return 1\n")
        anchor = old.capture(2, 3)
        new = Structure("class A:\n    def target(self):\n        return 1\nclass A:\n    pass\n")
        for method in ["flat", "tree"]:
            with self.assertRaises(SelectionError):
                new.select(anchor, method)

    def test_decorator_is_part_of_observation(self):
        index = Structure("@outer(\n    1\n)\ndef target():\n    pass\n")
        anchor = index.capture(1, 5)
        self.assertTrue(index.select(anchor, "tree").text.startswith("@outer("))
        with self.assertRaises(SelectionError):
            index.capture(4, 5)

    def test_no_execution_of_source(self):
        index = Structure("raise RuntimeError('must not execute')\ndef target():\n    pass\n")
        self.assertEqual(index.select(index.capture(2, 3), "tree").start, 2)

    def test_unknown_method_is_not_a_fallback(self):
        index = Structure("def target():\n    pass\n")
        with self.assertRaises(ValueError):
            index.select(index.capture(1, 2), "guess")


if __name__ == "__main__":
    unittest.main()
