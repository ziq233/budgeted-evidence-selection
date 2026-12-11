"""Handwritten branch/stopping invariants; no holdout fixture imports.

These examples test the declared header grammar and algorithmic controls,
not arbitrary semantic role binding or correctness on a task generator.
"""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.concord_tree_scoped_20261106.selection import project as old_project
from experiments.concord_tree_generalization_20261106.selection import render_nodes
from .selection import NEW_MODES, branch_bindings, project


def node(identifier, text, parent=None, source="doc.txt", refs=()):
    return {"id": identifier, "text": text, "parent": parent, "source": source, "refs": list(refs)}


def public(question, *nodes):
    return {"question": question, "nodes": list(nodes)}


def cost(value, ids):
    return len(render_nodes(value, ids).encode())


def branch_example(question=None):
    return public(question or "For relay in Valley site, report timeout, retries and maximum attempts after applying overrides.",
                  node("root", "Platform Meridian."),
                  node("good-site", "Site Valley.", parent="root"),
                  node("good", "Service relay. Timeout = 9; retries = 2.", parent="good-site"),
                  node("bad-site", "Site Coast.", parent="root"),
                  node("bad", "Service relay. Timeout and retries determine maximum attempts after applying overrides.", parent="bad-site"))


class BranchSelectionTests(unittest.TestCase):
    def assert_accounting(self, value, result, budget):
        ids, by_id = result["selected_ids"], {node["id"]: node for node in value["nodes"]}
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(ids) <= set(by_id))
        self.assertEqual(ids, [node["id"] for node in value["nodes"] if node["id"] in set(ids)])
        self.assertEqual(result["rendered"], render_nodes(value, ids))
        self.assertEqual(result["charged_bytes"], cost(value, ids))
        self.assertLessEqual(result["charged_bytes"], budget)
        seen, used, taken = set(), 0, set()
        self.assertLessEqual(len(result["trace"]), len(value["nodes"]) * len(result["demands"]))
        for step in result["trace"]:
            group, added = set(step["group"]), set(step["added"])
            self.assertIn(step["anchor"], group)
            self.assertEqual(set(step["reasons"]), group)
            self.assertEqual(added, group - seen)
            self.assertEqual(step["incremental_bytes"], cost(value, added))
            used += step["incremental_bytes"]
            self.assertEqual(step["used_bytes"], used)
            self.assertEqual(step["branch_score"], len(step["branch_witnesses"]))
            self.assertTrue(set(step["branch_witnesses"]) <= group)
            for witness in step["branch_witnesses"]:
                self.assertIn("public_branch_witness", step["reasons"][witness])
            for identifier in group:
                self.assertTrue(set(by_id[identifier]["refs"]) <= group)
            demand_anchor = step["demand"], step["anchor"]
            self.assertNotIn(demand_anchor, taken)
            taken.add(demand_anchor)
            seen.update(group)
        self.assertEqual((seen, used), (set(ids), result["charged_bytes"]))

    def test_explicit_branch_beats_wordier_wrong_branch(self):
        value = branch_example()
        budget = max(cost(value, {"good-site", "good"}), cost(value, {"bad-site", "bad"}))
        old = old_project(value, "demand_path_witness_refs", budget)
        self.assertEqual(old["trace"][0]["anchor"], "bad", "This fixture must reproduce the lexical ranking failure")
        for mode in ("branch_rank_refs", "branch_bound_refs"):
            with self.subTest(mode=mode):
                result = project(value, mode, budget)
                self.assertIn("good", result["selected_ids"])
                self.assertNotIn("bad", result["selected_ids"])
                self.assertEqual(result["trace"][0]["anchor"], "good")
                self.assertIn("bad", {item["anchor"] for item in result["excluded_anchors"][0]})
                self.assert_accounting(value, result, budget)

    def test_stopping_ablation_retains_same_query_word_in_distinct_fact_nodes(self):
        value = public("Report pressure.", node("a", "Primary reading. pressure = 10."),
                       node("b", "Secondary record. pressure = 20."))
        budget = cost(value, {"a", "b"})
        old = old_project(value, "demand_path_witness_refs", budget)
        ranked = project(value, "branch_rank_refs", budget)
        self.assertEqual(len(old["selected_ids"]), 1)
        self.assertEqual(ranked["selected_ids"], old["selected_ids"])
        for mode in ("branch_fill_only_refs", "branch_bound_refs"):
            with self.subTest(mode=mode):
                result = project(value, mode, budget)
                self.assertEqual(result["selected_ids"], ["a", "b"])
                self.assert_accounting(value, result, budget)

    def test_rank_only_without_recognized_binding_matches_old_policy_stepwise(self):
        value = public("Report alpha latency.\nReport beta attempts.",
                       node("root", "Global context: alpha beta."),
                       node("a", "Primary value. alpha latency uses ref-a.", parent="root", refs=("ref-a",)),
                       node("b", "Other record. beta attempts = 3.", parent="root"),
                       node("ref-a", "Latency is 9.", source="external.txt"))
        for budget in (0, 90, 180, 500, 5000):
            with self.subTest(budget=budget):
                previous = old_project(value, "demand_path_witness_refs", budget)
                current = project(value, "branch_rank_refs", budget)
                self.assertTrue(all(not bindings for bindings in current["bindings"]))
                for key in ("selected_ids", "rendered", "charged_bytes", "demands", "shared_context"):
                    self.assertEqual(current[key], previous[key])
                old_fields = ({key: row[key] for key in previous["trace"][0]} for row in current["trace"]) if previous["trace"] else []
                self.assertEqual(list(old_fields), previous["trace"])
                self.assert_accounting(value, current, budget)

    def test_flags_expose_exact_factorial_and_title_stopping_control(self):
        value = branch_example()
        expected = {"branch_fill_only_refs": (False, False, False), "branch_rank_refs": (True, True, False),
                    "branch_bound_refs": (True, False, False), "branch_title_refs": (True, True, True)}
        for mode, flags in expected.items():
            with self.subTest(mode=mode):
                result = project(value, mode, 5000)
                self.assertEqual((result["branch_routing"], result["requires_novel_query_feature"], result["whole_matched_subtree"]), flags)
                self.assertIs(result["demand_complete_claimed"], False)
                self.assertIs(result["explicit_references_followed"], True)

    def test_parallel_named_branches_are_both_permitted(self):
        value = branch_example("Compare relay timeout at Valley and Coast sites.")
        for mode in ("branch_rank_refs", "branch_bound_refs", "branch_title_refs"):
            with self.subTest(mode=mode):
                result = project(value, mode, 5000)
                self.assertEqual(set(result["bindings"][0][0]["allowed"]), {"good-site", "bad-site"})
                self.assertNotIn("good", {item["anchor"] for item in result["excluded_anchors"][0]})
                self.assertNotIn("bad", {item["anchor"] for item in result["excluded_anchors"][0]})
                self.assert_accounting(value, result, 5000)
        filled = project(value, "branch_bound_refs", 5000)
        self.assertTrue({"good", "bad"} <= set(filled["selected_ids"]))

    def test_multiple_demands_keep_separate_branch_constraints(self):
        value = branch_example("Report Valley relay timeout.\nReport Coast relay timeout.")
        for mode in ("branch_rank_refs", "branch_bound_refs", "branch_title_refs"):
            with self.subTest(mode=mode):
                result = project(value, mode, 5000)
                self.assertEqual(result["bindings"][0][0]["allowed"], ["good-site"])
                self.assertEqual(result["bindings"][1][0]["allowed"], ["bad-site"])
                self.assertTrue({"good", "bad"} <= set(result["selected_ids"]))
                self.assert_accounting(value, result, 5000)

    def test_repeated_demand_reuses_charged_branch_group(self):
        value = branch_example("Report Valley relay timeout.\nReport Valley relay timeout.")
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                result = project(value, mode, 5000)
                self.assertTrue({0, 1} <= {step["demand"] for step in result["trace"]})
                second = [step for step in result["trace"] if step["demand"] == 1]
                self.assertEqual(second[0]["incremental_bytes"], 0)
                self.assert_accounting(value, result, 5000)

    def test_whole_title_control_retains_complete_matched_subtree_and_ancestors(self):
        value = branch_example("Report Valley relay timeout.")
        value["nodes"].insert(3, node("extra", "Administrative text unrelated to requested values.", parent="good-site"))
        selected = {"root", "good-site", "good", "extra"}
        budget = cost(value, selected)
        result = project(value, "branch_title_refs", budget)
        self.assertEqual(set(result["selected_ids"]), selected)
        self.assert_accounting(value, result, budget)

    def test_binding_witness_cannot_be_used_without_budget(self):
        value = branch_example("Report Valley relay timeout.")
        leaf_budget = cost(value, {"good"})
        for mode in ("branch_rank_refs", "branch_bound_refs", "branch_title_refs"):
            with self.subTest(mode=mode):
                result = project(value, mode, leaf_budget)
                self.assertNotIn("good", result["selected_ids"])
                self.assert_accounting(value, result, leaf_budget)

    def test_references_cross_a_rejected_branch_and_follow_cycle_to_fixed_point(self):
        value = public("Report Valley relay timeout.",
                       node("root", "Platform Meridian."),
                       node("good-site", "Site Valley.", parent="root"),
                       node("good", "Service relay. Timeout uses foreign.", parent="good-site", refs=("foreign",)),
                       node("bad-site", "Site Coast.", parent="root"),
                       node("foreign", "Relay timeout cites remote.", parent="bad-site", refs=("remote",)),
                       node("remote", "Value 9; see foreign.", source="remote.txt", refs=("foreign",)))
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                result = project(value, mode, 5000)
                self.assertTrue({"good", "foreign", "remote"} <= set(result["selected_ids"]))
                if mode != "branch_fill_only_refs":
                    self.assertIn("foreign", {item["anchor"] for item in result["excluded_anchors"][0]})
                self.assert_accounting(value, result, 5000)

    def test_unrecognized_scope_numeric_labels_and_leading_fields_are_not_hard_filtered(self):
        pairs = (("Site Blue Ridge.", "Site Red Valley.", "Blue Ridge"),
                 ("Site 12.", "Site 34.", "12"),
                 ("Timeout main.", "Retries main.", "Timeout"))
        for left, right, query in pairs:
            value = public(query, node("root", "Container."), node("a", left, parent="root"), node("b", right, parent="root"))
            with self.subTest(left=left, right=right):
                self.assertEqual(branch_bindings(value, query), [])
                result = project(value, "branch_rank_refs", 1000)
                self.assertEqual(result["excluded_anchors"], [[]])

    def test_quotes_do_not_change_branch_identity(self):
        plain = branch_example("Report Valley relay timeout.")
        quoted = copy.deepcopy(plain)
        quoted["question"] = 'Report "Valley" relay timeout.'
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                left, right = project(plain, mode, 5000), project(quoted, mode, 5000)
                self.assertEqual(left["bindings"], right["bindings"])
                self.assertEqual(left["selected_ids"], right["selected_ids"])

    def test_output_key_suffix_does_not_create_branch_binding(self):
        plain = branch_example("Report Valley relay timeout.")
        altered = copy.deepcopy(plain)
        altered["question"] += ' Return exactly these answer keys: "Coast".'
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                left, right = project(plain, mode, 5000), project(altered, mode, 5000)
                self.assertEqual(left["bindings"], right["bindings"])
                self.assertEqual(left["selected_ids"], right["selected_ids"])

    def test_opaque_id_renaming_preserves_non_tied_binding_and_cost(self):
        value = branch_example()
        rename = {node["id"]: chr(65 + i) * len(node["id"]) for i, node in enumerate(value["nodes"])}
        altered = copy.deepcopy(value)
        for item in altered["nodes"]:
            item["id"] = rename[item["id"]]
            if item["parent"] is not None:
                item["parent"] = rename[item["parent"]]
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                left, right = project(value, mode, 5000), project(altered, mode, 5000)
                self.assertEqual([rename[identifier] for identifier in left["selected_ids"]], right["selected_ids"])
                self.assertEqual(left["charged_bytes"], right["charged_bytes"])

    def test_invalid_graph_budget_or_hidden_gold_is_rejected(self):
        good = public("Report timeout.", node("a", "Timeout = 9."))
        invalid = [
            {**good, "evaluator": {"answer": 9}}, {**good, "required_ids": ["a"]},
            public(good["question"], {**good["nodes"][0], "branch_gold": True}),
            public(good["question"], node("a", "Timeout.", parent="missing")),
            public(good["question"], node("a", "See missing.", refs=("missing",))),
            public(good["question"], node("a", "Timeout.", parent="b"), node("b", "Context.", parent="a")),
            public(good["question"], node("a", "Timeout.", parent="b"), node("b", "Context.", source="other.txt")),
        ]
        for mode in NEW_MODES:
            for index, value in enumerate(invalid):
                with self.subTest(mode=mode, invalid=index), self.assertRaises(ValueError):
                    project(value, mode, 1000)
            for budget in (-1, True, 3.5):
                with self.subTest(mode=mode, budget=budget), self.assertRaises(ValueError):
                    project(good, mode, budget)

    def test_selection_is_pure_deterministic_and_has_no_private_io(self):
        value = branch_example()
        before = copy.deepcopy(value)
        with patch("builtins.open", side_effect=AssertionError("Unexpected file access")), \
                patch.object(Path, "read_text", side_effect=AssertionError("Unexpected file access")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected file access")), \
                patch("socket.socket", side_effect=AssertionError("Unexpected network access")):
            for mode in NEW_MODES:
                self.assertEqual(project(value, mode, 5000), project(value, mode, 5000))
        self.assertEqual(value, before)


if __name__ == "__main__":
    unittest.main()
