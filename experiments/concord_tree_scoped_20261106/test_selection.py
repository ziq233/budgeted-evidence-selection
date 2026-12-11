"""Independent small-graph invariants; never imports evaluation fixtures.

These are development protocol/property checks, not held-out accuracy tests.
No assertion treats lexical matching as a proof of semantic sufficiency.
"""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.concord_tree_generalization_20261106.selection import render_nodes
from .selection import project


REF_MODES = ("demand_source_refs", "demand_tree_full", "demand_scoped_refs",
             "demand_path_witness_refs", "global_scoped_refs")
NEW_MODES = REF_MODES + ("demand_scoped_no_refs",)


def node(identifier, text, parent=None, source="doc.txt", refs=()):
    return {"id": identifier, "parent": parent, "source": source, "text": text, "refs": list(refs)}


def public(question, *nodes):
    return {"question": question, "nodes": list(nodes)}


def evidence_cost(value, ids):
    return len(render_nodes(value, ids).encode("utf-8"))


class ScopedSelectionInvariantTests(unittest.TestCase):
    def assert_rendered(self, value, result, budget):
        ids = result["selected_ids"]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(result["rendered"], render_nodes(value, ids))
        self.assertEqual(result["charged_bytes"], len(result["rendered"].encode("utf-8")))
        self.assertLessEqual(result["charged_bytes"], budget)
        seen, used = set(), 0
        for step in result["trace"]:
            group = set(step["group"])
            self.assertIn(step["anchor"], group)
            self.assertEqual(set(step["reasons"]), group)
            self.assertEqual(set(step["added"]), group - seen)
            self.assertEqual(step["incremental_bytes"], evidence_cost(value, step["added"]))
            used += step["incremental_bytes"]
            self.assertEqual(step["used_bytes"], used)
            seen.update(group)
        self.assertEqual(seen, set(ids))
        self.assertEqual(used, result["charged_bytes"])

    def test_explicit_references_follow_two_hops_and_terminate_on_cycle(self):
        value = public("For Alpha, report tolerance.",
                       node("a", "Alpha tolerance depends on dep-one.", refs=("dep-one",)),
                       node("dep-one", "Instruction from dep-two.", source="rules.txt", refs=("dep-two",)),
                       node("dep-two", "Rule from dep-one.", source="values.txt", refs=("dep-one",)))
        cost = evidence_cost(value, {"a", "dep-one", "dep-two"})
        for mode in REF_MODES:
            with self.subTest(mode=mode):
                result = project(value, mode, cost)
                self.assertEqual(set(result["selected_ids"]), {"a", "dep-one", "dep-two"})
                self.assert_rendered(value, result, cost)
        result = project(value, "demand_scoped_no_refs", cost)
        self.assertEqual(set(result["selected_ids"]), {"a"})

    def test_ancestor_and_reference_ancestor_dependencies_reach_fixed_point(self):
        value = public("Report Alpha tolerance.",
                       node("a", "Alpha tolerance = 4.", parent="policy"),
                       node("policy", "If approval depends on ref-one, apply its decision.", refs=("ref-one",)),
                       node("ref-one", "Refer to ref-two.", parent="remote-policy", source="remote.txt", refs=("ref-two",)),
                       node("remote-policy", "If blocked, consult ref-three.", source="remote.txt", refs=("ref-three",)),
                       node("ref-two", "Seven; see ref-one.", source="numbers.txt", refs=("ref-one",)),
                       node("ref-three", "Approved.", source="approval.txt"))
        ids = {n["id"] for n in value["nodes"]}
        cost = evidence_cost(value, ids)
        for mode in ("demand_scoped_refs", "demand_tree_full"):
            with self.subTest(mode=mode):
                result = project(value, mode, cost)
                self.assertEqual(set(result["selected_ids"]), ids)
                self.assert_rendered(value, result, cost)

    def test_negation_ancestor_without_query_overlap_is_retained(self):
        restrictions = ("If credentials fail, access must not be granted.",
                        "No external access.", "Never disclose.", "Guests cannot enter.",
                        "Guests can't enter.", "Access is not permitted.")
        for restriction in restrictions:
            value = public("Report Alpha tolerance.", node("gate", restriction),
                           node("a", "Alpha tolerance = 11.", parent="gate"))
            cost = evidence_cost(value, {"gate", "a"})
            for mode in ("demand_scoped_refs", "demand_scoped_no_refs"):
                with self.subTest(mode=mode, restriction=restriction):
                    result = project(value, mode, cost)
                    self.assertEqual(set(result["selected_ids"]), {"gate", "a"})
                    self.assert_rendered(value, result, cost)

    def test_shared_ancestor_is_rendered_and_charged_once_at_exact_budget(self):
        value = public("Report Alpha tolerance.\nReport Beta capacity.",
                       node("gate", "If 用户 is blocked, access must not be granted."),
                       node("a", "Alpha tolerance = 11.", parent="gate"),
                       node("b", "Beta capacity = 23.", parent="gate"))
        ids = {"gate", "a", "b"}
        cost = evidence_cost(value, ids)
        for mode in ("demand_scoped_refs", "demand_tree_full"):
            with self.subTest(mode=mode):
                result = project(value, mode, cost)
                self.assertEqual(set(result["selected_ids"]), ids)
                self.assertEqual(result["charged_bytes"], cost)
                self.assertEqual(result["rendered"].count(value["nodes"][0]["text"]), 1)
                self.assert_rendered(value, result, cost)

    def test_reference_closure_is_atomic_under_budget(self):
        value = public("Report Alpha tolerance.",
                       node("a", "Alpha tolerance depends on r1.", refs=("r1",)),
                       node("r1", "Use r2.", source="remote.txt", refs=("r2",)),
                       node("r2", "Seventeen.", source="numbers.txt"))
        complete_cost = evidence_cost(value, {"a", "r1", "r2"})
        for mode in REF_MODES:
            for budget in (0, 1, complete_cost - 1, complete_cost):
                with self.subTest(mode=mode, budget=budget):
                    result = project(value, mode, budget)
                    ids = set(result["selected_ids"])
                    if "a" in ids:
                        self.assertTrue({"r1", "r2"} <= ids)
                    if "r1" in ids:
                        self.assertIn("r2", ids)
                    self.assert_rendered(value, result, budget)

    def test_reference_routing_witness_is_retained_and_charged(self):
        # Only the unmatching bridge connects Alpha with the remote Beta fact.
        # Reading its target during ranking cannot be an uncharged route bonus.
        value = public("Report Alpha beta tolerance.",
                       node("a", "Alpha value.", parent="bridge"),
                       node("bridge", "See remote-ref.", refs=("remote-ref",)),
                       node("remote-ref", "Beta tolerance.", source="remote.txt"))
        small = evidence_cost(value, {"a"})
        complete = evidence_cost(value, {"a", "bridge", "remote-ref"})
        for mode in ("demand_source_refs", "demand_scoped_refs"):
            for budget in (small, complete):
                with self.subTest(mode=mode, budget=budget):
                    result = project(value, mode, budget)
                    for step in result["trace"]:
                        if step["anchor"] == "a":
                            self.assertTrue({"bridge", "remote-ref"} <= set(step["group"]))
                    if budget == complete:
                        self.assertEqual(set(result["selected_ids"]), {"a", "bridge", "remote-ref"})
                    self.assert_rendered(value, result, budget)
        omitted = project(value, "demand_scoped_no_refs", small)
        for step in omitted["trace"]:
            if step["group"] == ["a"]:
                self.assertLessEqual(step["route_score"], step["local_score"])

    def test_source_anchor_reference_is_closed_before_missing_witness_search(self):
        value = public("Report Alpha beta tolerance.",
                       node("a", "Alpha refers to remote-rule.", refs=("remote-rule",)),
                       node("remote-rule", "Beta tolerance = 17.", source="remote.txt"))
        budget = evidence_cost(value, {"a", "remote-rule"})
        result = project(value, "demand_source_refs", budget)
        self.assertEqual(set(result["selected_ids"]), {"a", "remote-rule"})
        self.assert_rendered(value, result, budget)

    def test_source_witness_choice_pays_for_whole_reference_closure(self):
        value = public("Report Alpha beta tolerance.",
                       node("a", "Alpha value."),
                       node("short", "See large-rule.", refs=("large-rule",)),
                       node("longer", "Consult compact-rule for its complete specification.", refs=("compact-rule",)),
                       node("large-rule", "Beta tolerance. " + "Unrelated archival description. " * 150, source="large.txt"),
                       node("compact-rule", "Beta tolerance.", source="compact.txt"))
        budget = evidence_cost(value, {"a", "longer", "compact-rule"})
        result = project(value, "demand_source_refs", budget)
        self.assertEqual(set(result["selected_ids"]), {"a", "longer", "compact-rule"})
        self.assert_rendered(value, result, budget)

    def test_last_task_paragraph_is_not_demoted_to_shared_instructions(self):
        value = public('Report Alpha tolerance.\nReport Beta capacity. Return exactly these answer keys: "alpha", "beta".',
                       node("a", "Alpha tolerance = 11."), node("b", "Beta capacity = 23."))
        budget = evidence_cost(value, {"a", "b"})
        for mode in NEW_MODES:
            if mode == "global_scoped_refs":
                continue  # Its explicit ablation deliberately merges demands.
            with self.subTest(mode=mode):
                result = project(value, mode, budget)
                self.assertEqual(result["demands"], ["Report Alpha tolerance.", "Report Beta capacity."])
                self.assertEqual(result["shared_context"], "")
                self.assertEqual(set(result["selected_ids"]), {"a", "b"})
                self.assertTrue({0, 1} <= {step["demand"] for step in result["trace"]})
                self.assert_rendered(value, result, budget)

    def test_same_demand_can_add_sibling_fields_in_later_round(self):
        value = public("For Alpha, report timeout and retry_limit.",
                       node("scope", "Organisation Alpha."),
                       node("timeout", "timeout = 17.", parent="scope"),
                       node("retry", "retry_limit = 3.", parent="scope"))
        budget = evidence_cost(value, {"scope", "timeout", "retry"})
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                result = project(value, mode, budget)
                self.assertEqual(set(result["selected_ids"]), {"scope", "timeout", "retry"})
                self.assert_rendered(value, result, budget)

    def test_quotes_are_not_hard_identity_constraints(self):
        plain = public("For Alpha, report current tolerance.", node("a", "Alpha tolerance = 11."))
        quoted = copy.deepcopy(plain)
        quoted["question"] = 'For "Alpha", report "current" tolerance.'
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                left, right = project(plain, mode, 1000), project(quoted, mode, 1000)
                self.assertEqual(left["selected_ids"], ["a"])
                self.assertEqual(right["selected_ids"], left["selected_ids"])
                self.assertEqual(right["rendered"], left["rendered"])

    def test_output_key_suffix_does_not_create_retrieval_features(self):
        plain = public("Report Alpha tolerance.", node("a", "Alpha tolerance = 11.", source="a.txt"),
                       node("bait", "unmatched_result extra unrelated explanation.", source="b.txt"))
        with_suffix = copy.deepcopy(plain)
        with_suffix["question"] += ' Return exactly these answer keys: "unmatched_result", "extra", "unrelated", "explanation".'
        budget = max(evidence_cost(plain, {"a"}), evidence_cost(plain, {"bait"}))
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                left, right = project(plain, mode, budget), project(with_suffix, mode, budget)
                self.assertEqual(left["selected_ids"], ["a"])
                self.assertEqual(right["selected_ids"], left["selected_ids"])
                self.assertEqual(right["rendered"], left["rendered"])

    def test_duplicate_demands_reuse_evidence_without_suppression_or_double_cost(self):
        single = public("Report Alpha tolerance.", node("a", "Alpha tolerance = 11."))
        repeated = copy.deepcopy(single)
        repeated["question"] += "\nReport Alpha tolerance."
        budget = evidence_cost(single, {"a"})
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                once, twice = project(single, mode, budget), project(repeated, mode, budget)
                self.assertEqual(twice["selected_ids"], once["selected_ids"])
                self.assertEqual(twice["selected_ids"], ["a"])
                self.assertEqual(twice["charged_bytes"], budget)
                self.assert_rendered(repeated, twice, budget)
                if mode != "global_scoped_refs":
                    self.assertEqual([step["demand"] for step in twice["trace"]], [0, 1])
                    self.assertEqual([step["incremental_bytes"] for step in twice["trace"]], [budget, 0])

    def test_internal_content_node_can_be_selected_as_anchor(self):
        value = public("Report Alpha tolerance.", node("a", "Alpha tolerance = 11."),
                       node("child", "Unrelated administrative archive.", parent="a"))
        budget = evidence_cost(value, {"a"})
        for mode in NEW_MODES:
            with self.subTest(mode=mode):
                result = project(value, mode, budget)
                self.assertEqual(result["selected_ids"], ["a"])
                self.assert_rendered(value, result, budget)

    def test_invalid_graphs_and_hidden_evaluator_fields_are_rejected(self):
        valid = public("Report Alpha tolerance.", node("a", "Alpha tolerance = 11."))
        bad = [
            {**valid, "evaluator": {"answers": {"x": "11"}}},
            {**valid, "required_ids": ["a"]},
            public(valid["question"], {**valid["nodes"][0], "is_relevant": True}),
            public(valid["question"], node("a", "Alpha tolerance.", parent="missing")),
            public(valid["question"], node("a", "Alpha tolerance.", refs=("missing",))),
            public(valid["question"], node("a", "Alpha tolerance.", refs=("b",)), node("b", "Seventeen.")),
            public(valid["question"], node("a", "Alpha tolerance.", parent="b"), node("b", "Archive.", parent="a")),
            public(valid["question"], node("a", "Alpha tolerance.", parent="b"), node("b", "Archive.", source="other.txt")),
            public(valid["question"], node("a", "Alpha tolerance."), node("a", "Duplicate ID.")),
        ]
        for mode in NEW_MODES:
            for index, value in enumerate(bad):
                with self.subTest(mode=mode, invalid=index), self.assertRaises(ValueError):
                    project(value, mode, 1000)
        for budget in (-1, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                project(valid, "demand_scoped_refs", budget)

    def test_selection_is_pure_deterministic_and_does_not_read_private_files(self):
        value = public("Report Alpha tolerance.", node("a", "Alpha tolerance = 11."))
        before = copy.deepcopy(value)
        with patch("builtins.open", side_effect=AssertionError("Unexpected file access")), \
                patch.object(Path, "read_text", side_effect=AssertionError("Unexpected file access")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected file access")), \
                patch("socket.socket", side_effect=AssertionError("Unexpected network access")):
            for mode in NEW_MODES:
                self.assertEqual(project(value, mode, 1000), project(value, mode, 1000))
        self.assertEqual(value, before)


if __name__ == "__main__":
    unittest.main()
