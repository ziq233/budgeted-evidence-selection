"""Semantic and leakage checks for the fixed public mechanism fixtures."""

import copy
import re
import unittest

from .fixtures import (DOMAINS, LAYOUTS, SEEDS, STATES, STRUCTURES, build_suite,
                       evaluate_public, make_case, public_snapshot)


class GeneralizationFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_suite()

    def test_complete_deterministic_design(self):
        self.assertEqual(len(self.cases), 36)
        self.assertEqual(len({case["id"] for case in self.cases}), 36)
        self.assertEqual(self.cases, build_suite())
        for case in self.cases:
            self.assertEqual(set(case["snapshots"]), set(STATES))
            self.assertEqual(set(case["evaluator"]), set(STATES))
            for state in STATES:
                public = case["snapshots"][state]
                self.assertEqual(case["evaluator"][state], evaluate_public(public, case["domain"]))
                self.assertEqual(set(public), {"question", "nodes"})
                self.assertTrue(all(isinstance(value, str) for value in case["evaluator"][state]["answers"].values()))
                self.assertFalse(re.search(r"^\s*\d+[.)]", public["question"], re.M))

    def test_layout_pairs_preserve_question_and_answers(self):
        for domain in DOMAINS:
            for seed in SEEDS:
                for structure in STRUCTURES:
                    a, b = [make_case(domain, seed, layout, structure) for layout in LAYOUTS]
                    for state in STATES:
                        self.assertEqual(a["snapshots"][state]["question"], b["snapshots"][state]["question"])
                        self.assertEqual(a["evaluator"][state]["answers"], b["evaluator"][state]["answers"])
                        self.assertEqual([n["id"] for n in a["snapshots"][state]["nodes"]],
                                         [n["id"] for n in b["snapshots"][state]["nodes"]])
                        self.assertLessEqual(len(a["evaluator"][state]["required_ids"]),
                                             len(b["evaluator"][state]["required_ids"]))

    def test_relevant_and_irrelevant_updates(self):
        for case in self.cases:
            initial = case["evaluator"]["initial"]["answers"]
            self.assertNotEqual(initial, case["evaluator"]["parent_changed"]["answers"])
            self.assertNotEqual(initial, case["evaluator"]["leaf_changed"]["answers"])
            self.assertEqual(initial, case["evaluator"]["unrelated_changed"]["answers"])
            for state in STATES[1:]:
                old = {n["id"]: n for n in case["snapshots"]["initial"]["nodes"]}
                new = {n["id"]: n for n in case["snapshots"][state]["nodes"]}
                self.assertEqual(set(old), set(new))
                changed = [key for key in old if old[key] != new[key]]
                self.assertEqual(len(changed), 1)
                key = changed[0]
                self.assertNotEqual(old[key]["text"], new[key]["text"])
                self.assertEqual({k: v for k, v in old[key].items() if k != "text"},
                                 {k: v for k, v in new[key].items() if k != "text"})
                self.assertEqual(case["snapshots"]["initial"]["question"], case["snapshots"][state]["question"])

    def test_explicit_cross_source_references_and_four_level_paths(self):
        for case in self.cases:
            public = public_snapshot(case)
            by_id = {node["id"]: node for node in public["nodes"]}
            depths = []
            for node in public["nodes"]:
                chain, cursor = [], node
                while cursor is not None:
                    self.assertNotIn(cursor["id"], chain)
                    chain.append(cursor["id"])
                    cursor = by_id.get(cursor["parent"])
                depths.append(len(chain))
                self.assertRegex(node["id"], r"^n[0-9a-f]{12}$")
                self.assertRegex(node["source"], r"^corpus/d[0-9a-f]{12}\.txt$")
                for ref in node["refs"]:
                    self.assertIn(by_id[ref]["source"] + "#" + ref, node["text"])
                    self.assertNotEqual(node["source"], by_id[ref]["source"])
            self.assertGreaterEqual(max(depths), 4)
            count = sum(bool(node["refs"]) for node in public["nodes"])
            self.assertEqual(count, 8 if case["structure"] == "cross_source" else 0)
            self.assertTrue(set(case["evaluator"]["initial"]["required_ids"]) <= set(by_id))

    def test_dense_queries_span_branches_and_public_answers_differ_by_domain(self):
        for case in self.cases:
            answers = case["evaluator"]["initial"]["answers"]
            self.assertEqual(len(answers), 16 if case["structure"] == "local_dense" else 2)
            if case["domain"] == "software":
                self.assertTrue(all(value.isdecimal() for value in answers.values()))
            elif case["domain"] == "policy":
                self.assertIn("eligible", answers.values())
                self.assertIn("ineligible", case["evaluator"]["parent_changed"]["answers"].values())
            else:
                self.assertIn("available", answers.values())
                self.assertIn("unavailable", case["evaluator"]["parent_changed"]["answers"].values())
                self.assertIn("none", case["evaluator"]["parent_changed"]["answers"].values())

    def test_public_boundary_ignores_labels_and_evaluator_is_text_sensitive(self):
        for case in self.cases:
            before = public_snapshot(case)
            changed = copy.deepcopy(case)
            changed["evaluator"] = {"hidden": "SECRET-ANSWER-MARKER"}
            changed["domain"] = "ignored-metadata"
            self.assertEqual(before, public_snapshot(changed))
            self.assertNotIn("SECRET-ANSWER-MARKER", str(public_snapshot(changed)))
        # Recompute after changing a visible value, rather than trusting any
        # latent generator variables or the saved evaluator answer.
        case = make_case("software", 41, "concentrated", "local_sparse")
        public = public_snapshot(case)
        required = set(case["evaluator"]["initial"]["required_ids"])
        for node in public["nodes"]:
            if node["id"] in required:
                node["text"] = re.sub(r"retry_limit = \d+", "retry_limit = 99", node["text"])
        derived = evaluate_public(public, "software")
        self.assertEqual(derived["answers"]["request-a.retry_limit"], "99")

    def test_reference_certificate_tracks_used_fields_not_all_ancestors(self):
        for case in self.cases:
            public = public_snapshot(case)
            required = set(case["evaluator"]["initial"]["required_ids"])
            nodes = {node["id"]: node for node in public["nodes"]}
            self.assertTrue(all("note." not in nodes[node_id]["text"] for node_id in required))
            if case["layout"] == "concentrated":
                self.assertTrue(all(nodes[node_id]["parent"] is not None for node_id in required))
                self.assertTrue(all("container." not in nodes[node_id]["text"] for node_id in required))
        # An ineligible policy answer does not require the payment amount;
        # an unavailable catalogue answer does not require its price entry.
        for domain in ("policy", "catalog"):
            case = make_case(domain, 41, "ancestor_separated", "cross_source")
            initial = set(case["evaluator"]["initial"]["required_ids"])
            changed = set(case["evaluator"]["parent_changed"]["required_ids"])
            self.assertLess(len(changed), len(initial))


if __name__ == "__main__":
    unittest.main()
