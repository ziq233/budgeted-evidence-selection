"""Independent public semantics, paired controls and held-out boundary tests."""
import copy
import re
import unittest

from .fixtures import (DOMAINS, LAYOUTS, SEEDS, STATES, STRUCTURES, build_suite,
                       evaluate_public, make_case, public_snapshot)


class ScopedFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_suite()

    def test_fixed_design_public_schema_and_reproducibility(self):
        self.assertEqual(len(self.cases), 36)
        self.assertEqual(len({case["id"] for case in self.cases}), 36)
        self.assertEqual(self.cases, build_suite())
        for case in self.cases:
            self.assertEqual(set(case["snapshots"]), set(STATES))
            for state, public in case["snapshots"].items():
                self.assertEqual(set(public), {"question", "nodes"})
                self.assertEqual(evaluate_public(public, case["domain"]), case["evaluator"][state])
                self.assertTrue(all(isinstance(value, str) for value in case["evaluator"][state]["answers"].values()))
                question, keys = public["question"].split("Return exactly these answer keys: ")
                self.assertNotIn('"', question)
                self.assertFalse(re.search(r"^\s*\d+[.)]", question, re.M))
                self.assertEqual(set(re.findall(r'"([^"]+)"', keys)), set(case["evaluator"][state]["answers"]))

    def test_paired_layouts_keep_questions_answers_and_hierarchy(self):
        for domain, seed, structure in ((d, s, t) for d in DOMAINS for s in SEEDS for t in STRUCTURES):
            a, b = [make_case(domain, seed, layout, structure) for layout in LAYOUTS]
            for state in STATES:
                self.assertEqual(a["snapshots"][state]["question"], b["snapshots"][state]["question"])
                self.assertEqual(a["evaluator"][state]["answers"], b["evaluator"][state]["answers"])
                for x, y in zip(a["snapshots"][state]["nodes"], b["snapshots"][state]["nodes"]):
                    self.assertEqual({k: v for k, v in x.items() if k != "text"},
                                     {k: v for k, v in y.items() if k != "text"})

    def test_document_preorder_and_explicit_reference_boundary(self):
        for case in self.cases:
            public = public_snapshot(case)
            nodes = {node["id"]: node for node in public["nodes"]}
            positions = {node["id"]: index for index, node in enumerate(public["nodes"])}
            depths = []
            for node in public["nodes"]:
                self.assertRegex(node["id"], r"^n[0-9a-f]{12}$")
                self.assertRegex(node["source"], r"^corpus/d[0-9a-f]{12}\.txt$")
                depth, cursor = 1, node
                while cursor["parent"] is not None:
                    self.assertLess(positions[cursor["parent"]], positions[cursor["id"]])
                    self.assertEqual(nodes[cursor["parent"]]["source"], cursor["source"])
                    cursor = nodes[cursor["parent"]]
                    depth += 1
                depths.append(depth)
                for ref in node["refs"]:
                    self.assertIn(nodes[ref]["source"]+"#"+ref, node["text"])
                    self.assertNotEqual(nodes[ref]["source"], node["source"])
            self.assertEqual(max(depths), 4)
            self.assertEqual(sum(bool(node["refs"]) for node in public["nodes"]),
                             8 if case["structure"] == "cross_source" else 0)
            # The descendants of each node form one contiguous document span.
            for ancestor in nodes:
                members = []
                for node in public["nodes"]:
                    cursor = node["id"]
                    while cursor is not None and cursor != ancestor:
                        cursor = nodes[cursor]["parent"]
                    if cursor == ancestor:
                        members.append(positions[node["id"]])
                self.assertEqual(members, list(range(min(members), max(members)+1)))

    def test_updates_change_only_one_public_node_and_have_expected_effect(self):
        for case in self.cases:
            baseline = case["evaluator"]["initial"]["answers"]
            self.assertNotEqual(baseline, case["evaluator"]["parent_changed"]["answers"])
            self.assertNotEqual(baseline, case["evaluator"]["leaf_changed"]["answers"])
            self.assertEqual(baseline, case["evaluator"]["unrelated_changed"]["answers"])
            original = case["snapshots"]["initial"]
            for state in STATES[1:]:
                current = case["snapshots"][state]
                self.assertEqual(original["question"], current["question"])
                changed = [(a, b) for a, b in zip(original["nodes"], current["nodes"]) if a != b]
                self.assertEqual(len(changed), 1)
                a, b = changed[0]
                self.assertEqual({k: v for k, v in a.items() if k != "text"},
                                 {k: v for k, v in b.items() if k != "text"})

    def test_software_hard_ceiling_and_first_attempt_semantics(self):
        case = make_case("software", 61, "concentrated", "local_sparse")
        public = public_snapshot(case)
        required = set(case["evaluator"]["initial"]["required_ids"])
        target = next(node for node in public["nodes"] if node["id"] in required and "Service relay." in node["text"])
        text = target["text"]
        ceiling = int(re.search(r"Hard timeout ceiling: (\d+)", text).group(1))
        retries = int(re.search(r"Local retry override: (\d+)", text).group(1))
        answer = case["evaluator"]["initial"]["answers"]
        self.assertEqual(answer["request-a.effective_timeout_ms"], str(ceiling))
        self.assertEqual(answer["request-a.max_attempts"], str(retries+1))
        self.assertEqual(case["evaluator"]["parent_changed"]["answers"]["request-a.effective_timeout_ms"], str(ceiling+7))
        self.assertEqual(case["evaluator"]["leaf_changed"]["answers"]["request-a.effective_timeout_ms"], str(ceiling-9))

    def test_partial_waiver_does_not_waive_residence_and_leaf_change_is_effective(self):
        for seed in SEEDS:
            case = make_case("policy", seed, "concentrated", "local_dense")
            public = public_snapshot(case)
            self.assertIn("Student applicants may disregard only the income ceiling", "\n".join(n["text"] for n in public["nodes"]))
            self.assertEqual(case["evaluator"]["initial"]["answers"]["request-a.eligibility"], "eligible")
            self.assertEqual(case["evaluator"]["parent_changed"]["answers"]["request-a.eligibility"], "ineligible")
            self.assertEqual(case["evaluator"]["parent_changed"]["answers"]["request-a.granted_credits"], "0")
            before = int(case["evaluator"]["initial"]["answers"]["request-a.granted_credits"])
            after = int(case["evaluator"]["leaf_changed"]["answers"]["request-a.granted_credits"])
            self.assertEqual(after-before, 11)

    def test_whole_pack_rounding_and_single_handling_charge(self):
        checked_non_multiple = False
        for seed in SEEDS:
            case = make_case("catalog", seed, "concentrated", "local_sparse")
            public = public_snapshot(case)
            required = set(case["evaluator"]["initial"]["required_ids"])
            text = next(n["text"] for n in public["nodes"] if n["id"] in required and "Offer Orbit." in n["text"])
            size = int(re.search(r"Pack size: (\d+)", text).group(1))
            price = int(re.search(r"Pack price: (\d+)", text).group(1))
            handling = int(re.search(r"One-time handling: (\d+)", text).group(1))
            quantity = int(re.search(r"(?:quote|for) (\d+) units", public["question"]).group(1))
            packs, remainder = divmod(quantity, size)
            if remainder:
                packs += 1
                checked_non_multiple = True
            self.assertEqual(case["evaluator"]["initial"]["answers"]["request-a.total_price"], str(packs*price+handling))
            self.assertEqual(case["evaluator"]["leaf_changed"]["answers"]["request-a.total_price"], str(packs*(price+7)+handling))
            self.assertEqual(case["evaluator"]["parent_changed"]["answers"]["request-a.total_price"], "none")
        self.assertTrue(checked_non_multiple)

    def test_labels_are_not_public_and_interpreter_uses_visible_facts(self):
        for case in self.cases:
            modified = copy.deepcopy(case)
            modified["evaluator"] = {"secret": "GOLD-MARKER"}
            modified["domain"] = "not-selector-input"
            self.assertEqual(public_snapshot(case), public_snapshot(modified))
            self.assertNotIn("GOLD-MARKER", str(public_snapshot(modified)))
            expected_count = 16 if case["structure"] == "local_dense" else 2
            self.assertEqual(len(case["evaluator"]["initial"]["answers"]), expected_count)
        case = make_case("software", 61, "concentrated", "local_sparse")
        public = public_snapshot(case)
        for node in public["nodes"]:
            node["text"] = re.sub(r"Local retry override: \d+", "Local retry override: 20", node["text"])
        result = evaluate_public(public, "software")
        self.assertEqual(result["answers"]["request-a.max_attempts"], "21")


if __name__ == "__main__":
    unittest.main()
