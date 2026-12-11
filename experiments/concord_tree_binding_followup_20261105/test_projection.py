"""Independent contract tests for the public, item-aware selector.

Small fixtures target correctness of evidence/provenance and budget handling;
they are not the development twelve or the held-out structural screen.
"""
import copy
import hashlib
import math
from collections import Counter
import unittest
from unittest.mock import patch

from experiments.concord_demand.projection import candidate_blocks
from experiments.concord_tree_binding_20261105.projection import body, public_components
from experiments.concord_tree_identity_20261105.projection import (
    identity_matches, source_navigation,
)
from .projection import NEW_MODES, _masked_words, project, query_items, words


def world(question, split=False, extra_note=False):
    """Four crossed identities ensure attributes must stay in the same item."""
    records = [
        ("a", "Archive 2", "Zone 7", "ventilation fans", "day shift"),
        ("b", "Archive 3", "Zone 8", "circulation pumps", "night shift"),
        ("c", "Archive 4", "Zone 9", "ventilation fans", "night shift"),
        ("d", "Archive 5", "Zone 6", "circulation pumps", "day shift"),
    ]
    stock = [{"role": "system", "content": "Answer using public references."},
             {"role": "user", "content": question}]
    parts, positions, source_texts = {}, {}, {}
    for key, title, alias, activity, shift in records:
        source = f"corpus/{key}.txt"
        header = f"Title: {title}\nAliases: {alias}\n"
        if split:
            header += f"Applicability: equipment = {activity}.\n"
        attrs = f"shift = {shift}." if split else f"equipment = {activity}; shift = {shift}."
        condition = (f"Applicability: {attrs} An observed load of at least 10 units "
                     "uses the high allocation; a smaller load uses the low allocation.\n")
        value = "The low allocation provides 4 units; the high allocation provides 8 units.\n"
        texts = {"header": header, "condition": condition, "value": value}
        if extra_note:
            texts["note"] = "Return the requested response after recording the observation.\n"
        texts = {name: f"Source: {source}\n{text}" for name, text in texts.items()}
        version = hashlib.sha256("".join(texts.values()).encode()).hexdigest()
        source_texts[source] = "".join(texts.values())
        for name, text in texts.items():
            index = len(stock)
            stock.append({"role": "tool", "tool_call_id": f"call-{key}-{name}", "content": text})
            parts[index] = [{"block_id": f"{key}-{name}", "text": text,
                             "scope": {"sources": [[source, version]], "transform": "verbatim"}}]
            positions[key, name] = (index, 0)
    inventory = "Available current sources:\n" + "\n".join(sorted(source_texts))
    stock.append({"role": "tool", "tool_call_id": "inventory", "content": inventory})
    parts[len(stock)-1] = [{"block_id": "inventory", "text": inventory, "scope": None}]
    return stock, parts, positions


QUESTION = (
    "Evaluate independently:\n"
    "1. For ventilation fans on the day shift, observed load is 12 units.\n"
    "2. For circulation pumps on the night shift, observed load is 7 units.\n"
    "Use the high or low allocation and return the selected units."
)


class ItemSelectionContracts(unittest.TestCase):
    def test_explicit_query_contract_and_original_measurements(self):
        items, instruction = query_items(QUESTION)
        self.assertEqual(len(items), 2)
        self.assertIn("12 units", items[0])
        self.assertNotIn("1.", items[0])
        self.assertIn("return", instruction)
        with self.assertRaisesRegex(ValueError, "explicit numbered"):
            query_items("Please answer this unnumbered question.")
        stock, parts, _ = world(QUESTION)
        for mode in NEW_MODES:
            sent, stats = project(stock, parts, mode, 10000)
            self.assertEqual(sent[1], stock[1])
            self.assertTrue(all(not term.isdecimal() for group in stats["discriminative_terms"] for term in group))

    def test_distinct_items_keep_attribute_conjunctions(self):
        stock, parts, positions = world(QUESTION)
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                sent, stats = project(stock, parts, mode, 10000)
                self.assertEqual([step["source"] for step in stats["item_trace"]],
                                 ["corpus/a.txt", "corpus/b.txt"])
                kept = set(map(tuple, stats["kept_positions"]))
                for key in ("a", "b"):
                    self.assertIn(positions[key, "condition"], kept)
                    self.assertIn(positions[key, "value"], kept)
                self.assertNotIn(positions["c", "condition"], kept)
                self.assertNotIn(positions["d", "condition"], kept)

    def test_numeric_titles_and_aliases_remain_identity_features(self):
        question = ("1. For Archive 2, observed load is 99 units.\n"
                    "2. For the record named Zone 8, observed load is 1 unit.\n"
                    "Return the selected high or low allocation units.")
        stock, parts, _ = world(question)
        for mode in NEW_MODES:
            _, stats = project(stock, parts, mode, 10000)
            self.assertEqual([step["source"] for step in stats["item_trace"]],
                             ["corpus/a.txt", "corpus/b.txt"])

    def test_route_witness_text_is_retained_and_charged(self):
        question = ("1. For ventilation fans on the day shift, observed load is 12 units.\n"
                    "Use the high or low allocation and return selected units.")
        stock, parts, positions = world(question, split=True)
        nav = source_navigation(stock, parts)
        needed = [positions["a", key] for key in ("header", "condition", "value")]
        needed_bytes = sum(len(parts[i][j]["text"].encode()) for i, j in needed)
        sent, stats = project(stock, parts, "item_routed_bundle", needed_bytes + nav["extra_bytes"])
        kept = set(map(tuple, stats["kept_positions"]))
        self.assertEqual(kept, set(needed))
        self.assertEqual(stats["old_kept_bytes"], needed_bytes)
        self.assertEqual(stats["charged_bytes"], needed_bytes + nav["extra_bytes"])
        for i, j in needed:
            self.assertIn(parts[i][j]["text"], sent[i]["content"])
        # A route descriptor is not part of the uncharged title/alias directory.
        self.assertNotIn("ventilation fans", nav["content"])

    def test_route_witness_does_not_inflate_primary_local_score(self):
        question = ("1. For ventilation fans on the day shift, observed load is 12 units.\n"
                    "Use the high or low allocation and return the requested response.")
        stock, parts, positions = world(question, split=True, extra_note=True)
        _, stats = project(stock, parts, "item_routed_bundle", 10000)
        candidates, _ = candidate_blocks(stock, parts)
        components, _ = public_components(candidates)
        views = [set().union(*(words(body(candidates[i]["text"])) for i in group)) for group in components]
        branches = {}
        for k, group in enumerate(components):
            branches.setdefault(candidates[group[0]]["branch"], set()).update(views[k])
        df = Counter(word for view in branches.values() for word in view)
        weights = {word: math.log(1+(len(branches)-count+.5)/(count+.5)) for word, count in df.items()}
        items, instruction = query_items(question)
        nav = source_navigation(stock, parts)
        item_terms = _masked_words(items[0], identity_matches(items[0], nav, include_aliases=True))
        query = item_terms | words(instruction)
        step = stats["item_trace"][0]
        expected_pair = {positions["a", "condition"], positions["a", "value"]}
        primary = next(k for k, group in enumerate(components)
                       if {tuple(candidates[i]["position"]) for i in group} == expected_pair)
        self.assertIn(primary, step["components"])
        expected = sum(weights[word] for word in query & views[primary])
        union_score = sum(weights[word] for word in query & set().union(*(views[k] for k in step["components"])))
        self.assertAlmostEqual(step["local_score"], expected)
        self.assertGreater(union_score, expected)
        self.assertEqual(len(step["components"]), 2)

    def test_budget_and_repeated_item_deduplication(self):
        item = "For Archive 2, observed load is 12 units."
        question = f"1. {item}\n2. {item}\nReturn the high or low allocation units."
        stock, parts, _ = world(question)
        nav = source_navigation(stock, parts)
        for mode in NEW_MODES:
            _, stats = project(stock, parts, mode, 10000)
            self.assertEqual(stats["item_trace"][1]["incremental_bytes"], 0)
            observed = sum(len(parts[i][j]["text"].encode()) for i, j in stats["kept_positions"])
            self.assertEqual(stats["charged_bytes"], observed + nav["extra_bytes"])
            _, empty = project(stock, parts, mode, nav["extra_bytes"])
            self.assertEqual(empty["old_kept_bytes"], 0)
            self.assertEqual(empty["has_public_candidate"], [False, False])
            with self.assertRaisesRegex(ValueError, "Navigation exceeds"):
                project(stock, parts, mode, nav["extra_bytes"] - 1)

    def test_projection_preserves_inputs_protocol_and_has_no_external_label_reads(self):
        stock, parts, _ = world(QUESTION)
        original = copy.deepcopy((stock, parts))
        for mode in NEW_MODES:
            # The selector has no evaluator argument and may not open an answer
            # file or external source to discover one during its calculation.
            with patch("builtins.open", side_effect=AssertionError("Selector attempted external read")), \
                    patch("pathlib.Path.open", side_effect=AssertionError("Selector attempted path read")):
                sent, _ = project(stock, parts, mode, 2000)
            self.assertEqual((stock, parts), original)
            self.assertEqual(len(sent), len(stock))
            for old, new in zip(stock, sent):
                self.assertEqual({k: v for k, v in old.items() if k != "content"},
                                 {k: v for k, v in new.items() if k != "content"})
                if old["role"] == "user":
                    self.assertEqual(old, new)

    def test_invalid_budget_and_provenance_fail_explicitly(self):
        stock, parts, _ = world(QUESTION)
        for mode in NEW_MODES:
            for budget in (-1, 2.4, True):
                with self.subTest(mode=mode, budget=budget), self.assertRaises(ValueError):
                    project(stock, parts, mode, budget)
            bad_stock, bad_parts = copy.deepcopy((stock, parts))
            first = min(bad_parts)
            bad_parts[first][0]["scope"]["sources"].append(["corpus/extra.txt", "version"])
            with self.assertRaisesRegex(ValueError, "one source"):
                project(bad_stock, bad_parts, mode, 10000)
            bad_stock, bad_parts = copy.deepcopy((stock, parts))
            bad_parts[first][0]["scope"]["sources"][0][1] = "conflicting-version"
            with self.assertRaisesRegex(ValueError, "Conflicting current versions"):
                project(bad_stock, bad_parts, mode, 10000)


if __name__ == "__main__":
    unittest.main()
