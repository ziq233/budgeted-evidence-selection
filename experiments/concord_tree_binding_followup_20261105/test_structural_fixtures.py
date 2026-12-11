"""Checks of stimulus semantics and paired experimental controls, no model."""
import copy
import hashlib
import json
import re
import unittest

from .structural_fixtures import build_cases, make_case, public_case


class StructuralFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_cases()

    def test_fixed_complete_design_and_provenance(self):
        self.assertEqual(len(self.cases), 108)
        self.assertEqual(len({c["id"] for c in self.cases}), 108)
        self.assertEqual(self.cases, build_cases())
        for case in self.cases:
            by_id = {b["id"]: b for b in case["blocks"]}
            self.assertEqual(len(by_id), len(case["blocks"]))
            self.assertTrue(set(case["evaluator"]["required_ids"]) <= set(by_id))
            self.assertEqual(len(case["sources"]), 6)
            for source in case["sources"]:
                self.assertEqual(hashlib.sha256(source["text"].encode()).hexdigest(), source["version"])
                blocks = [b for b in case["blocks"] if b["source"] == source["source"]]
                self.assertEqual(len(blocks), case["evaluator"]["source_block_counts"][source["source"]])
                self.assertTrue(all(b["text"] in source["text"] and b["version"] == source["version"] for b in blocks))

    def test_answers_recomputed_from_public_text(self):
        for case in self.cases:
            blocks = {b["id"]: b for b in case["blocks"]}
            derived = []
            for expected in case["evaluator"]["conditions"]:
                entry = expected["entry"]
                condition = blocks[entry+"-condition"]["text"]
                value = blocks[entry+"-value"]["text"]
                threshold = int(re.search(r"at least (\d+) units", condition).group(1))
                low = int(re.search(r"basic allocation band provides (\d+)", value).group(1))
                high = int(re.search(r"extended allocation band provides (\d+)", value).group(1))
                self.assertEqual(threshold, expected["public_threshold"])
                self.assertIn(f"Allocation reference: {expected['value_source']}#{entry}.", condition)
                self.assertEqual(blocks[entry+"-value"]["source"], expected["value_source"])
                if case["factors"]["operation"] == "direct_low":
                    selected = low
                else:
                    line = next(line for line in case["question"].splitlines() if line.startswith(f"{expected['item']}. "))
                    workload = int(re.search(r"workload is (\d+) units", line).group(1))
                    selected = high if workload >= threshold else low
                    self.assertEqual(workload, expected["observed_load"])
                self.assertEqual(selected, expected["selected_value"])
                derived.append(selected)
            operation = case["factors"]["operation"]
            if operation == "sum":
                answer = f"total_allocation={sum(derived)}"
            elif operation == "maximum":
                self.assertEqual(derived.count(max(derived)), 1)
                answer = ("allocations=" + ",".join(map(str, derived)) +
                          f"; maximum_item={derived.index(max(derived))+1}; allocation={max(derived)}")
            else:
                answer = "allocations=" + ",".join(map(str, derived))
            self.assertEqual(answer, case["evaluator"]["answer"])

    def test_paired_controls_preserve_values_targets_and_corpus(self):
        for seed in (21, 22):
            base = make_case("sum", "local_sparse", "named", "together", seed)
            for reference in ("alias", "descriptive"):
                other = make_case("sum", "local_sparse", reference, "together", seed)
                self.assertEqual(base["blocks"], other["blocks"])
                self.assertEqual(base["sources"], other["sources"])
                self.assertEqual(base["evaluator"]["conditions"], other["evaluator"]["conditions"])
            for operation in ("maximum", "direct_low"):
                other = make_case(operation, "local_sparse", "named", "together", seed)
                self.assertEqual(base["blocks"], other["blocks"])
                self.assertEqual(base["evaluator"]["query_target_sources"], other["evaluator"]["query_target_sources"])
            for layout in ("split",):
                other = make_case("sum", "local_sparse", "named", layout, seed)
                self.assertEqual(base["evaluator"]["conditions"], other["evaluator"]["conditions"])
                self.assertEqual(base["evaluator"]["source_block_counts"], other["evaluator"]["source_block_counts"])
            cross = make_case("sum", "cross_source_sparse", "named", "together", seed)
            self.assertEqual(base["evaluator"]["answer"], cross["evaluator"]["answer"])
            self.assertEqual(base["evaluator"]["query_target_sources"], cross["evaluator"]["query_target_sources"])
            self.assertEqual(base["evaluator"]["source_block_counts"], cross["evaluator"]["source_block_counts"])
            self.assertTrue(all(c["source"] != c["value_source"] for c in cross["evaluator"]["conditions"]))
            dense = make_case("sum", "local_dense", "named", "together", seed)
            self.assertEqual(base["blocks"], dense["blocks"])
            self.assertEqual(len(dense["evaluator"]["conditions"]), 6)

    def test_descriptive_identity_requires_conjunction_and_split_header(self):
        for case in self.cases:
            if case["factors"]["reference"] != "descriptive":
                continue
            identities = [b for b in case["blocks"] if b["id"].endswith("-identity")]
            conditions = [b for b in case["blocks"] if b["id"].endswith("-condition")]
            corpus = {source["source"]: source["text"] for source in case["sources"]}
            for target in case["evaluator"]["descriptor_constraints"]:
                a, b = target["attributes"].values()
                self.assertEqual(sum(a in text for text in corpus.values()), 2)
                self.assertEqual(sum(b in text for text in corpus.values()), 3)
                self.assertEqual(sum(a in text and b in text for text in corpus.values()), 1)
            if case["factors"]["descriptor_placement"] == "split":
                self.assertTrue(all("Applicability: activity" in b["text"] for b in identities))
                self.assertTrue(all("activity =" not in b["text"] for b in conditions))
                self.assertEqual(len(case["evaluator"]["descriptor_ids"]), case["factors"]["target_count"])
            else:
                self.assertTrue(all("activity =" not in b["text"] for b in identities))
                self.assertTrue(all("activity =" in b["text"] for b in conditions))

    def test_public_boundary_is_invariant_to_evaluator_labels(self):
        for case in self.cases:
            original = json.dumps(public_case(case), sort_keys=True)
            mutated = copy.deepcopy(case)
            mutated["evaluator"] = {"answer": "unrelated-secret-label", "fact_ids": ["bad"]}
            mutated["factors"] = {"secret": "irrelevant"}
            self.assertEqual(original, json.dumps(public_case(mutated), sort_keys=True))
            self.assertNotIn("evaluator", public_case(case))
            self.assertTrue(all(set(b) == {"source", "version", "text"} for b in public_case(case)["blocks"]))


if __name__ == "__main__":
    unittest.main()
