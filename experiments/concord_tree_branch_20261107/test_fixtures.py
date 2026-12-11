"""Public-semantics and isolation tests, with no selector or model calls."""

import copy
import re
import unittest

from .fixtures import (DOMAINS, LAYOUTS, RULES, SEEDS, STATES, STRUCTURES,
                       build_suite, evaluate_public, make_case, public_snapshot)


def replace_text(public, replacements):
    changed = copy.deepcopy(public)
    for node in changed["nodes"]:
        for pattern, replacement in replacements:
            node["text"] = re.sub(pattern, replacement, node["text"])
    return changed


class BranchFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_suite()

    def test_fixed_design_and_reproducibility(self):
        self.assertEqual(len(self.cases), 48)
        self.assertEqual(len({c["id"] for c in self.cases}), 48)
        self.assertEqual(self.cases, build_suite())
        for case in self.cases:
            self.assertEqual(set(case["snapshots"]), set(STATES))
            for state, public in case["snapshots"].items():
                self.assertEqual(set(public), {"question", "nodes"})
                self.assertEqual(evaluate_public(public, case["domain"]), case["evaluator"][state])
                wording, suffix = public["question"].split("Return exactly these answer keys: ")
                self.assertNotIn('"', wording)
                self.assertIn("bare decimal integer strings", wording)
                self.assertEqual(set(re.findall(r'"([^"]+)"', suffix)), set(case["evaluator"][state]["answers"]))
                for key, value in case["evaluator"][state]["answers"].items():
                    self.assertIsInstance(value, str)
                    if not key.endswith(".decision"):
                        self.assertRegex(value, r"^\d+$")

    def test_layout_pairing_preserves_question_facts_and_answers(self):
        for domain in DOMAINS:
            for seed in SEEDS:
                for structure in STRUCTURES:
                    a, b = [make_case(domain, seed, layout, structure) for layout in LAYOUTS]
                    for state in STATES:
                        self.assertEqual(a["snapshots"][state]["question"], b["snapshots"][state]["question"])
                        self.assertEqual(a["evaluator"][state]["answers"], b["evaluator"][state]["answers"])
                        left, right = a["snapshots"][state]["nodes"], b["snapshots"][state]["nodes"]
                        self.assertEqual(len(left), len(right))
                        for x, y in zip(left, right):
                            self.assertEqual({k: v for k, v in x.items() if k != "text"},
                                             {k: v for k, v in y.items() if k != "text"})

    def test_preorder_opaque_identifiers_and_public_references(self):
        local_links = remote_links = 0
        for case in self.cases:
            public = public_snapshot(case)
            nodes = {n["id"]: n for n in public["nodes"]}
            order = {n["id"]: i for i, n in enumerate(public["nodes"])}
            depths = []
            for node in public["nodes"]:
                self.assertRegex(node["id"], r"^n[0-9a-f]{12}$")
                self.assertRegex(node["source"], r"^corpus/d[0-9a-f]{12}\.txt$")
                depth, current = 1, node
                while current["parent"] is not None:
                    self.assertLess(order[current["parent"]], order[current["id"]])
                    self.assertEqual(current["source"], nodes[current["parent"]]["source"])
                    current = nodes[current["parent"]]
                    depth += 1
                depths.append(depth)
                for ref in node["refs"]:
                    self.assertIn(nodes[ref]["source"]+"#"+ref, node["text"])
                    if nodes[ref]["source"] == node["source"]:
                        local_links += 1
                        self.assertEqual(case["domain"], "workflow")
                        self.assertNotEqual(nodes[ref]["parent"], node["parent"])
                    else:
                        remote_links += 1
                        self.assertEqual(case["structure"], "cross_source")
            self.assertEqual(max(depths), 4)
            for ancestor in nodes:
                descendants = []
                for node in public["nodes"]:
                    current = node["id"]
                    while current is not None and current != ancestor:
                        current = nodes[current]["parent"]
                    if current == ancestor:
                        descendants.append(order[node["id"]])
                self.assertEqual(descendants, list(range(min(descendants), max(descendants)+1)))
        self.assertGreater(local_links, 0)
        self.assertGreater(remote_links, 0)

    def test_single_text_updates_are_effective_and_unrelated_update_is_not(self):
        for case in self.cases:
            initial = case["snapshots"]["initial"]
            baseline = case["evaluator"]["initial"]["answers"]
            for state in STATES[1:]:
                current = case["snapshots"][state]
                self.assertEqual(initial["question"], current["question"])
                changes = [(x, y) for x, y in zip(initial["nodes"], current["nodes"]) if x != y]
                self.assertEqual(len(changes), 1)
                a, b = changes[0]
                self.assertEqual({k: v for k, v in a.items() if k != "text"},
                                 {k: v for k, v in b.items() if k != "text"})
                if state == "unrelated_changed":
                    self.assertEqual(baseline, case["evaluator"][state]["answers"])
                else:
                    self.assertNotEqual(baseline, case["evaluator"][state]["answers"])

    def test_reference_certificates_are_sufficient_without_other_text(self):
        for case in self.cases:
            for state in STATES:
                public = public_snapshot(case, state)
                gold = case["evaluator"][state]
                kept = set(gold["required_ids"])
                for node in public["nodes"]:
                    if node["id"] not in kept:
                        node["text"], node["refs"] = "", []
                self.assertEqual(evaluate_public(public, case["domain"])["answers"], gold["answers"])

    def test_resource_packing_floor_override_and_zero_boundary(self):
        original = public_snapshot(make_case("software", 71, "concentrated", "local_sparse"))
        public = replace_text(original, [
            (r"Installed memory: \d+ GiB", "Installed memory: 23 GiB"),
            (r"Reserved memory: \d+ GiB", "Reserved memory: 4 GiB"),
            (r"Inherited memory per worker: \d+ GiB", "Inherited memory per worker: 7 GiB"),
            (r"Local memory per worker: \d+ GiB\.", "Local memory per worker: 6 GiB."),
            (r"No local memory assignment; use the inherited memory per worker\.", "Local memory per worker: 6 GiB."),
            (r"Queue multiplier: \d+\.", "Queue multiplier: 3."),
        ])
        self.assertEqual(evaluate_public(public, "software")["answers"],
                         {"request-a.worker_slots": "3", "request-a.queue_limit": "9"})
        inherited = replace_text(public, [(r"Local memory per worker: 6 GiB\.",
                                          "No local memory assignment; use the inherited memory per worker.")])
        self.assertEqual(evaluate_public(inherited, "software")["answers"],
                         {"request-a.worker_slots": "2", "request-a.queue_limit": "6"})
        exhausted = replace_text(public, [(r"Reserved memory: 4 GiB", "Reserved memory: 30 GiB")])
        self.assertEqual(set(evaluate_public(exhausted, "software")["answers"].values()), {"0"})

    def test_priority_decision_veto_and_alternative_route(self):
        public = public_snapshot(make_case("policy", 71, "concentrated", "local_sparse"))
        public["question"] = re.sub(r"reports \d+ volunteer hours and \d+ years", "reports 12 volunteer hours and 3 years", public["question"])
        public = replace_text(public, [
            (r"Direct-service threshold: \d+ hours", "Direct-service threshold: 10 hours"),
            (r"Membership threshold: \d+ years", "Membership threshold: 2 years"),
            (r"Automatic processing: \d+ days", "Automatic processing: 2 days"),
            (r"Review processing: \d+ days", "Review processing: 7 days"),
            (r"Endorsement status: endorsed", "Endorsement status: absent"),
        ])
        self.assertEqual(evaluate_public(public, "policy")["answers"],
                         {"request-a.decision": "automatic", "request-a.processing_days": "2"})
        veto = replace_text(public, [(r"Restriction status: clear", "Restriction status: active")])
        self.assertEqual(evaluate_public(veto, "policy")["answers"],
                         {"request-a.decision": "rejected", "request-a.processing_days": "0"})
        public["question"] = public["question"].replace("12 volunteer hours", "9 volunteer hours")
        self.assertEqual(evaluate_public(public, "policy")["answers"]["request-a.decision"], "rejected")
        reviewed = replace_text(public, [(r"Endorsement status: absent", "Endorsement status: endorsed")])
        self.assertEqual(evaluate_public(reviewed, "policy")["answers"],
                         {"request-a.decision": "review", "request-a.processing_days": "7"})
        reviewed["question"] = reviewed["question"].replace("3 years of membership", "1 years of membership")
        self.assertEqual(evaluate_public(reviewed, "policy")["answers"]["request-a.decision"], "rejected")

    def test_marginal_bands_after_allowance_and_zero_boundary(self):
        public = public_snapshot(make_case("catalog", 71, "concentrated", "cross_source"))
        public["question"] = re.sub(r"price \d+ Nimbus", "price 12 Nimbus", public["question"])
        public = replace_text(public, [
            (r"Included allowance: \d+ units", "Included allowance: 4 units"),
            (r"First price band: \d+ billable units", "First price band: 3 billable units"),
            (r"First-band rate: \d+ credits", "First-band rate: 10 credits"),
            (r"Overage rate: \d+ credits", "Overage rate: 2 credits"),
        ])
        self.assertEqual(evaluate_public(public, "catalog")["answers"],
                         {"request-a.billable_units": "8", "request-a.total_charge": "40"})
        public["question"] = public["question"].replace("price 12 Nimbus", "price 7 Nimbus")
        self.assertEqual(evaluate_public(public, "catalog")["answers"],
                         {"request-a.billable_units": "3", "request-a.total_charge": "30"})
        public["question"] = public["question"].replace("price 7 Nimbus", "price 2 Nimbus")
        self.assertEqual(set(evaluate_public(public, "catalog")["answers"].values()), {"0"})

    def test_dependency_join_and_maintenance_touching_boundaries(self):
        public = public_snapshot(make_case("workflow", 71, "ancestor_separated", "local_sparse"))
        public["question"] = re.sub(r"no earlier than minute \d+", "no earlier than minute 10", public["question"])
        public = replace_text(public, [
            (r"Line opening: minute \d+", "Line opening: minute 5"),
            (r"Predecessor A completed at minute \d+", "Predecessor A completed at minute 13"),
            (r"Predecessor B completed at minute \d+", "Predecessor B completed at minute 18"),
            (r"Maintenance starts at minute \d+ and ends at minute \d+", "Maintenance starts at minute 20 and ends at minute 30"),
            (r"Execution duration: \d+ minutes", "Execution duration: 4 minutes"),
        ])
        self.assertEqual(evaluate_public(public, "workflow")["answers"],
                         {"request-a.start_minute": "30", "request-a.finish_minute": "34"})
        touch = replace_text(public, [(r"Execution duration: 4 minutes", "Execution duration: 2 minutes")])
        self.assertEqual(evaluate_public(touch, "workflow")["answers"],
                         {"request-a.start_minute": "18", "request-a.finish_minute": "20"})
        public["question"] = public["question"].replace("no earlier than minute 10", "no earlier than minute 30")
        self.assertEqual(evaluate_public(public, "workflow")["answers"],
                         {"request-a.start_minute": "30", "request-a.finish_minute": "34"})

    def test_dense_cases_have_different_semantic_routes_and_label_isolation(self):
        for case in self.cases:
            altered = copy.deepcopy(case)
            altered["evaluator"] = {"secret": "DO-NOT-EXPOSE"}
            altered["domain"] = "not-public"
            self.assertEqual(public_snapshot(case), public_snapshot(altered))
            expected = 16 if case["structure"] == "local_dense" else 2
            self.assertEqual(len(case["evaluator"]["initial"]["answers"]), expected)
        for seed in SEEDS:
            case = make_case("policy", seed, "ancestor_separated", "local_dense")
            decisions = {v for k, v in case["evaluator"]["initial"]["answers"].items() if k.endswith(".decision")}
            self.assertEqual(decisions, {"automatic", "review", "rejected"})
            case = make_case("catalog", seed, "concentrated", "local_dense")
            self.assertIn("0", case["evaluator"]["initial"]["answers"].values())

    def test_invalid_or_unrecognized_public_facts_raise(self):
        public = public_snapshot(make_case("workflow", 71, "concentrated", "cross_source"))
        broken = copy.deepcopy(public)
        node = next(n for n in broken["nodes"] if n["refs"])
        node["text"] = node["text"].replace(node["refs"][0], "missing-link")
        with self.assertRaises(ValueError):
            evaluate_public(broken, "workflow")
        public = public_snapshot(make_case("software", 71, "concentrated", "local_sparse"))
        unrecognized = replace_text(public, [(re.escape(RULES["software"]), "An unspecified allocation rule applies.")])
        with self.assertRaises(ValueError):
            evaluate_public(unrecognized, "software")
        conflicting = replace_text(public, [(r"Installed memory: \d+ GiB\.",
                                             "Installed memory: 23 GiB. Installed memory: 24 GiB.")])
        with self.assertRaises(ValueError):
            evaluate_public(conflicting, "software")


if __name__ == "__main__":
    unittest.main()
