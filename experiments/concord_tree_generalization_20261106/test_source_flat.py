"""Contract tests for the independently implemented flat source postings."""
import copy
import unittest
from unittest.mock import patch

from experiments.concord_tree_binding_followup_20261105.test_projection import QUESTION, world
from experiments.concord_tree_identity_20261105.projection import source_navigation
from .source_flat import MODE, project


class FlatSourceContracts(unittest.TestCase):
    def test_no_delegation_to_routed_project(self):
        stock, parts, positions = world(QUESTION, split=True)
        with patch("experiments.concord_tree_binding_followup_20261105.projection.project",
                   side_effect=AssertionError("Delegated to old routed selector")), \
                patch("builtins.open", side_effect=AssertionError("External file read")), \
                patch("pathlib.Path.open", side_effect=AssertionError("External path read")):
            _, stats = project(stock, parts, budget=10000)
        self.assertEqual([step["source"] for step in stats["item_trace"]], ["corpus/a.txt", "corpus/b.txt"])
        kept = set(map(tuple, stats["kept_positions"]))
        for source in ("a", "b"):
            for name in ("header", "condition", "value"):
                self.assertIn(positions[source, name], kept)
        self.assertEqual(stats["method"], MODE)

    def test_complete_witness_cost_and_unchanged_evidence(self):
        question = ("1. For ventilation fans on the day shift, observed load is 12 units.\n"
                    "Use the high or low allocation and return selected units.")
        stock, parts, positions = world(question, split=True)
        before = copy.deepcopy((stock, parts))
        nav = source_navigation(stock, parts)
        required = {positions["a", name] for name in ("header", "condition", "value")}
        exact = sum(len(parts[i][j]["text"].encode()) for i, j in required) + nav["extra_bytes"]
        sent, stats = project(stock, parts, budget=exact)
        self.assertEqual(set(map(tuple, stats["kept_positions"])), required)
        self.assertEqual(stats["charged_bytes"], exact)
        self.assertEqual((stock, parts), before)
        for i, j in required:
            self.assertIn(parts[i][j]["text"], sent[i]["content"])
        for original, projected in zip(stock, sent):
            self.assertEqual({k: v for k, v in original.items() if k != "content"},
                             {k: v for k, v in projected.items() if k != "content"})
        self.assertEqual(stock[1], sent[1])

    def test_repeated_items_share_charged_rows(self):
        item = "For Archive 2, observed load is 12 units."
        stock, parts, _ = world(f"1. {item}\n2. {item}\nReturn the high or low allocation units.")
        _, stats = project(stock, parts, budget=10000)
        self.assertEqual(stats["item_trace"][1]["incremental_bytes"], 0)
        self.assertEqual(stats["old_kept_bytes"], sum(len(parts[i][j]["text"].encode())
                                                   for i, j in stats["kept_positions"]))

    def test_numeric_alias_is_not_confused_with_measurement(self):
        stock, parts, _ = world("1. For Zone 8, observed load is 12 units.\nReturn the high or low allocation units.")
        _, stats = project(stock, parts, budget=10000)
        self.assertEqual(stats["item_trace"][0]["source"], "corpus/b.txt")
        self.assertFalse(any(term.isdecimal() for group in stats["discriminative_terms"] for term in group))

    def test_invalid_contracts_raise_instead_of_substitution(self):
        stock, parts, _ = world(QUESTION)
        nav = source_navigation(stock, parts)
        for budget in (-1, True, 2.5, nav["extra_bytes"]-1):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                project(stock, parts, budget=budget)
        with self.assertRaises(ValueError):
            project(stock, parts, mode="item_routed_bundle", budget=10000)
        unnumbered, unnumbered_parts, _ = world("Return selected allocation units.")
        with self.assertRaisesRegex(ValueError, "explicit numbered"):
            project(unnumbered, unnumbered_parts, budget=10000)
        bad = copy.deepcopy(parts)
        bad[min(bad)][0]["scope"]["sources"][0][1] = "wrong-current-version"
        with self.assertRaisesRegex(ValueError, "Conflicting current versions"):
            project(stock, bad, budget=10000)

    def test_no_body_budget_is_explicitly_empty(self):
        stock, parts, _ = world(QUESTION)
        nav = source_navigation(stock, parts)
        _, stats = project(stock, parts, budget=nav["extra_bytes"])
        self.assertEqual(stats["kept_positions"], [])
        self.assertEqual(stats["has_public_candidate"], [False, False])
        self.assertEqual(stats["charged_bytes"], nav["extra_bytes"])


if __name__ == "__main__":
    unittest.main()
