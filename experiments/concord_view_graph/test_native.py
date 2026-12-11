"""Native tool contracts checked against the independent official adapter."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.concord_query_refresh.test_views import fixture
from experiments.concord_query_refresh.views import HotpotViews
from .core import Engine
from .native import DOMAIN, HotpotSnapshotBackend, NativeViewRegistry, query_contract


class NativeContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter, self.runtime, self.registry = fixture(self.root, {})
        self.oracle = HotpotViews(self.adapter)
        self.next_query = 0

    def tearDown(self):
        self.temp.cleanup()

    def put(self, filename, lines=None, *, title=None, sentences=None):
        payload = {"title": title or filename}
        if lines is not None:
            payload["lines"] = lines
        if sentences is not None:
            payload["sentences"] = sentences
        path = self.root / DOMAIN / (filename + ".json")
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def compare(self, name, args):
        self.next_query += 1
        engine = Engine(HotpotSnapshotBackend(self.adapter))
        query_id = f"test-{self.next_query}"
        state = engine.register_query(query_contract(name, args, query_id))
        self.assertEqual(state.content, self.oracle.evaluate(name, args))
        return engine, query_id

    def test_grep_regex_literals_case_context_and_glob_filters(self):
        self.put("a", ["heading", "[Amber]. one", "amber two", "before",
                       "AMBER [word].", "after", "ending"], title="A title")
        self.put("b", ["AMBER [Amber]. other", "no match"])
        patterns = (r"\[\w+\]\.", "amber", "[Amber].", "missing", "")
        for pattern in patterns:
            for fixed in (False, True):
                for insensitive in (False, True):
                    for glob in (None, "a*.json", "corpus/original/*.json", "**/b.json",
                                 "missing*.json", " *.json ", r"corpus\original\a.json"):
                        args = {"pattern": pattern, "fixed_strings": fixed,
                                "case_insensitive": insensitive}
                        if glob is not None:
                            args["glob"] = glob
                        with self.subTest(args=args):
                            self.compare("grep", args)

    def test_grep_global_limit_promotes_later_candidates_after_removal(self):
        for filename in ("a", "b", "c"):
            self.put(filename, [f"needle {index}" for index in range(60)])
        args = {"pattern": "needle"}
        engine, query_id = self.compare("grep", args)
        self.assertEqual(engine.read(query_id).content.count("path: "), 100)
        self.assertNotIn("path: corpus/original/c.json", engine.read(query_id).content)
        self.put("a", ["ordinary"])
        engine.refresh()
        result = engine.read(query_id).content
        self.assertEqual(result, self.oracle.evaluate("grep", args))
        self.assertEqual(result.count("path: "), 100)
        self.assertIn("path: corpus/original/c.json", result)

    def test_glob_limit_membership_and_content_changes(self):
        for index in range(105):
            self.put(f"doc{index:03}", ["body"])
        args = {"pattern": "*.json"}
        engine, query_id = self.compare("glob", args)
        initial = engine.read(query_id)
        self.assertEqual(len(initial.content.splitlines()), 100)
        self.put("doc000", ["changed contents"])
        work = engine.refresh()
        self.assertEqual(work.get("part_evaluations", 0), 0)
        self.assertEqual(engine.read(query_id).result_revision, initial.result_revision)
        # This removes only a file created by this test in its temporary directory.
        (self.root / DOMAIN / "doc000.json").unlink()
        engine.refresh()
        self.assertEqual(engine.read(query_id).content, self.oracle.evaluate("glob", args))
        self.assertTrue(engine.read(query_id).content.endswith("doc100.json"))
        self.put("aaa", ["new first member"])
        engine.refresh()
        self.assertEqual(engine.read(query_id).content, self.oracle.evaluate("glob", args))
        self.assertTrue(engine.read(query_id).content.startswith(DOMAIN + "/aaa.json"))

    def test_read_ranges_source_case_and_whitespace_follow_official_semantics(self):
        self.put("mixed", ["first", "second", "third", "fourth"], title="Mixed Title")
        for source in (DOMAIN + "/mixed.json", " CORPUS/ORIGINAL/MIXED.JSON ", "mixed title"):
            for bounds in (None, (1, 1), (2, 3), (2, 99), (10, 20), (3, 1), (0, 2), (-2, 4)):
                args = {"path": source}
                if bounds:
                    args.update(start_line=bounds[0], end_line=bounds[1])
                with self.subTest(args=args):
                    self.compare("read_file", args)
        with self.assertRaises(ValueError):
            query_contract("read_file", {"path": DOMAIN + "/mixed.json", "start_line": 1}, "bad")

    def test_empty_domain_negative_tools_and_missing_read(self):
        for name, args in (("grep", {"pattern": "needle"}), ("glob", {"pattern": "*.json"})):
            engine, query_id = self.compare(name, args)
            self.assertEqual(engine.read(query_id).content, "No matches.")
            self.put("new", ["needle"])
            engine.refresh()
            self.assertEqual(engine.read(query_id).content, self.oracle.evaluate(name, args))
            (self.root / DOMAIN / "new.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.oracle.evaluate("read_file", {"path": "missing"})
        with self.assertRaises(FileNotFoundError):
            Engine(HotpotSnapshotBackend(self.adapter)).register_query(
                query_contract("read_file", {"path": "missing"}, "read-missing"))

    def test_duplicate_title_last_wins_and_title_remapping_is_observed(self):
        self.put("a", ["needle from a"], title="Shared")
        self.put("z", ["needle from z"], title="Shared")
        for name, args in (("read_file", {"path": "sHaReD"}),
                           ("grep", {"path": "sHaReD", "pattern": "needle"})):
            engine, query_id = self.compare(name, args)
            self.assertIn("from z", engine.read(query_id).content)
            self.put("z", ["needle from renamed z"], title="Renamed")
            engine.refresh()
            self.assertEqual(engine.read(query_id).content, self.oracle.evaluate(name, args))
            self.assertIn("from a", engine.read(query_id).content)
            self.put("zz", ["needle from added zz"], title="Shared")
            engine.refresh()
            self.assertEqual(engine.read(query_id).content, self.oracle.evaluate(name, args))
            self.assertIn("from added zz", engine.read(query_id).content)
            (self.root / DOMAIN / "zz.json").unlink()
            self.put("z", ["needle from z"], title="Shared")

    def test_path_filter_and_glob_intersection_with_title_lookup(self):
        self.put("a", ["needle"], title="Chosen")
        self.put("b", ["needle"])
        for source in (DOMAIN + "/a.json", "chosen", " CORPUS/ORIGINAL/A.JSON "):
            for glob in ("*.json", "a.json", "b.json", "missing*.json"):
                self.compare("grep", {"path": source, "pattern": "needle", "glob": glob})

    def test_sentence_fallback_and_empty_lines_match_official_loading(self):
        self.put("sentences", [], sentences=["alpha", "needle β", "gamma"])
        self.put("empty", [])
        for source in (DOMAIN + "/sentences.json", DOMAIN + "/empty.json"):
            self.compare("read_file", {"path": source})
            self.compare("grep", {"path": source, "pattern": "needle|alpha"})

    def test_registered_query_copies_caller_arguments(self):
        self.put("a", ["needle", "other"])
        args = {"pattern": "needle"}
        engine, query_id = self.compare("grep", args)
        args["pattern"] = "other"
        self.put("a", ["needle changed", "other"])
        engine.refresh()
        self.assertEqual(engine.read(query_id).content,
                         self.oracle.evaluate("grep", {"pattern": "needle"}))

    def test_invalid_regex_is_rejected_without_silent_literal_conversion(self):
        self.put("a", ["[literal"])
        with self.assertRaises(Exception) as oracle_error:
            self.oracle.evaluate("grep", {"pattern": "["})
        with self.assertRaises(type(oracle_error.exception)):
            query_contract("grep", {"pattern": "["}, "bad-regex")
        self.compare("grep", {"pattern": "[", "fixed_strings": True})

    def test_malformed_document_after_glob_registration_is_rejected(self):
        path = self.put("a", ["body"])
        manager = NativeViewRegistry(self.registry, self.runtime, self.adapter, verify_oracle=False)
        block = manager.execute("glob", {"pattern": "*.json"}).block
        old_content = block.content
        path.write_text("{not valid JSON", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.oracle.evaluate("glob", {"pattern": "*.json"})
        with self.assertRaises(json.JSONDecodeError):
            manager.refresh()
        self.assertEqual(block.content, old_content)
        with self.assertRaises(RuntimeError):
            manager.refresh()

    def test_refresh_failure_does_not_publish_earlier_view_updates(self):
        self.put("a", ["before a"])
        doomed = self.put("b", ["before b"])
        manager = NativeViewRegistry(self.registry, self.runtime, self.adapter, verify_oracle=False)
        first = manager.execute("read_file", {"path": DOMAIN + "/a.json"}).block
        second = manager.execute("read_file", {"path": DOMAIN + "/b.json"}).block
        before = (first.content, second.content)
        self.put("a", ["changed a"])
        doomed.unlink()  # Temporary test fixture only.
        with self.assertRaises(FileNotFoundError):
            manager.refresh()
        self.assertEqual((first.content, second.content), before)
        with self.assertRaises(RuntimeError):
            manager.execute("glob", {"pattern": "*.json"})

    def test_valid_json_with_invalid_document_shape_is_not_silently_accepted(self):
        for payload in (["not an object"], {"title": 42, "lines": ["body"]},
                        {"title": "a", "lines": [42]}, {"title": "a", "sentences": 42}):
            with self.subTest(payload=payload):
                path = self.put("a", ["body"])
                manager = NativeViewRegistry(self.registry, self.runtime, self.adapter,
                                             verify_oracle=False)
                manager.execute("glob", {"pattern": "*.json"})
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(Exception):
                    self.oracle.evaluate("glob", {"pattern": "*.json"})
                with self.assertRaises(Exception):
                    manager.refresh()

    def test_index_rebuild_error_does_not_publish_any_new_block(self):
        self.put("a", ["before"])
        manager = NativeViewRegistry(self.registry, self.runtime, self.adapter, verify_oracle=False)
        block = manager.execute("read_file", {"path": DOMAIN + "/a.json"}).block
        before_content = block.content
        before_refs = block.source_set
        before_index = copy.deepcopy(self.runtime.source_index.by_source)
        self.put("a", ["changed"])
        with patch.object(type(self.runtime.source_index), "rebuild",
                          side_effect=RuntimeError("injected index rebuild failure")):
            with self.assertRaisesRegex(RuntimeError, "injected index rebuild failure"):
                manager.refresh()
        self.assertEqual(block.content, before_content)
        self.assertEqual(block.source_set, before_refs)
        self.assertEqual(self.runtime.source_index.by_source, before_index)
        with self.assertRaises(RuntimeError):
            manager.refresh()


if __name__ == "__main__":
    unittest.main()
