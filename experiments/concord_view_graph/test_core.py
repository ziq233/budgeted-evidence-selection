"""Adversarial, model-free checks of the query-result consistency contract."""

import random
import unittest

from .core import Engine, PartitionQuery, Snapshot


class MemoryBackend:
    def __init__(self, records=None):
        self.records = dict(records or {})
        self.revision = 0

    def snapshot(self):
        return Snapshot(self.revision, self.records)

    def replace(self, records):
        self.records = dict(records)
        self.revision += 1


def render(parts):
    return "\n".join(f"{key}={value}" for key, value in parts.items())


def match_query(query_id="search", prefix="", needle="needle"):
    return PartitionQuery(query_id, prefix,
                          lambda key, value: value if needle in value else None,
                          render)


def direct_result(records, prefix, needle):
    """Independent complete-query oracle; never reads engine partitions."""
    scope = prefix.rstrip("/")
    return "\n".join(
        f"{key}={records[key]}" for key in sorted(records)
        if (not scope or key == scope or key.startswith(scope + "/"))
        and needle in records[key]
    )


class CoreContractTests(unittest.TestCase):
    def test_random_updates_equal_independent_complete_query(self):
        rng = random.Random(20261026)
        backend = MemoryBackend({"docs/a": "needle 0", "docs2/a": "other"})
        configurations = [(mode, dispatcher) for mode in ("full", "affected_full", "incremental")
                          for dispatcher in ("flat", "tree")]
        engines = [Engine(backend, mode=mode, dispatcher=dispatcher)
                   for mode, dispatcher in configurations]
        specs = (("all", "", "needle"), ("docs", "docs", "needle"),
                 ("missing", "new", "missing"), ("overlap", "docs/a", ""))
        for engine in engines:
            for query_id, prefix, needle in specs:
                engine.register_query(match_query(query_id, prefix, needle))
        keys = ("docs/a", "docs/a/child", "docs/b", "docs/c", "docs2/a",
                "new/a", "new/b", "elsewhere/z")
        for step in range(250):
            records = dict(backend.records)
            key = rng.choice(keys)
            if rng.randrange(4) == 0:
                records.pop(key, None)
            else:
                records[key] = rng.choice(("needle", "missing", "ordinary", "")) + str(step)
            backend.replace(records)
            for (mode, dispatcher), engine in zip(configurations, engines):
                engine.refresh()
                for query_id, prefix, needle in specs:
                    with self.subTest(step=step, query=query_id,
                                      mode=mode, dispatcher=dispatcher):
                        self.assertEqual(engine.read(query_id).content,
                                         direct_result(records, prefix, needle))

    def test_empty_negative_query_observes_later_member_and_deletion(self):
        backend = MemoryBackend()
        engine = Engine(backend)
        initial = engine.register_query(match_query(prefix="docs"))
        self.assertEqual(initial.content, "")
        backend.replace({"docs/a": "ordinary"})
        engine.refresh()
        self.assertEqual(engine.read("search").content, "")
        self.assertEqual(engine.read("search").result_revision, initial.result_revision)
        backend.replace({"docs/a": "needle"})
        engine.refresh()
        self.assertEqual(engine.read("search").content, "docs/a=needle")
        backend.replace({})
        engine.refresh()
        self.assertEqual(engine.read("search").content, "")
        self.assertEqual(engine.read("search").result_revision, initial.result_revision + 2)

    def test_previously_nonmatching_partition_enters_existing_result(self):
        backend = MemoryBackend({"a": "needle one", "b": "ordinary"})
        engine = Engine(backend)
        engine.register_query(match_query())
        backend.replace({"a": "needle one", "b": "needle two"})
        engine.refresh()
        self.assertEqual(engine.read("search").content,
                         "a=needle one\nb=needle two")

    def test_membership_only_ignores_contents_but_not_add_remove(self):
        calls = []

        def member(key, value):
            calls.append(key)
            return key

        backend = MemoryBackend({"docs/a": "before"})
        engine = Engine(backend)
        initial = engine.register_query(PartitionQuery("members", "docs", member,
                                                       lambda parts: ",".join(parts), True))
        calls.clear()
        backend.replace({"docs/a": "after"})
        engine.refresh()
        self.assertEqual(calls, [])
        self.assertEqual(engine.read("members").result_revision, initial.result_revision)
        backend.replace({"docs/a": "after", "docs/b": "new"})
        engine.refresh()
        self.assertEqual(calls, ["docs/b"])
        self.assertEqual(engine.read("members").content, "docs/a,docs/b")
        backend.replace({"docs/b": "new"})
        engine.refresh()
        self.assertEqual(engine.read("members").content, "docs/b")

    def test_scope_boundaries_match_flat_and_tree_dispatch(self):
        backend = MemoryBackend({"docs": "needle root", "docs/a": "needle child",
                                 "docs2/a": "needle outside", "doc": "needle other"})
        engines = [Engine(backend, dispatcher=d) for d in ("flat", "tree")]
        for engine in engines:
            engine.register_query(match_query(prefix="docs"))
            self.assertEqual(engine.read("search").content,
                             "docs=needle root\ndocs/a=needle child")
        backend.replace({**backend.records, "docs2/b": "needle new outside"})
        for engine in engines:
            before = engine.read("search")
            engine.refresh()
            after = engine.read("search")
            self.assertEqual(after.content, before.content)
            self.assertEqual(after.result_revision, before.result_revision)

    def test_top_k_reducer_tracks_unselected_candidates(self):
        backend = MemoryBackend({"scope/b": "2", "scope/c": "3", "scope/d": "4"})
        engine = Engine(backend)
        engine.register_query(PartitionQuery("top", "scope", lambda key, value: value,
                                             lambda parts: ",".join(list(parts)[:2])))
        self.assertEqual(engine.read("top").content, "scope/b,scope/c")
        backend.replace({**backend.records, "scope/a": "1"})
        engine.refresh()
        self.assertEqual(engine.read("top").content, "scope/a,scope/b")
        backend.replace({"scope/c": "3", "scope/d": "4"})
        engine.refresh()
        self.assertEqual(engine.read("top").content, "scope/c,scope/d")

    def test_output_equality_retains_result_revision_and_derived_value(self):
        calls = []
        backend = MemoryBackend({"a": "needle", "b": "ordinary before"})
        engine = Engine(backend)
        initial = engine.register_query(match_query())

        def derive(values):
            calls.append(values)
            return "derived:" + values[0]

        derived = engine.register_derived("summary", ("search",), derive)
        backend.replace({"a": "needle", "b": "ordinary after"})
        engine.refresh()
        after = engine.ensure("summary")
        self.assertEqual(engine.read("search").result_revision, initial.result_revision)
        self.assertEqual(after.content, derived.content)
        self.assertEqual(after.result_revision, derived.result_revision)
        self.assertEqual(len(calls), 1)

    def test_equal_intermediate_result_stops_transitive_recomputation(self):
        calls = {"middle": 0, "leaf": 0}
        backend = MemoryBackend({"a": "needle one"})
        engine = Engine(backend)
        engine.register_query(match_query())

        def middle(values):
            calls["middle"] += 1
            return "present" if values[0] else "absent"

        def leaf(values):
            calls["leaf"] += 1
            return "decision:" + values[0]

        middle_state = engine.register_derived("middle", ("search",), middle)
        leaf_state = engine.register_derived("leaf", ("middle",), leaf)
        backend.replace({"a": "needle two"})
        engine.refresh()
        self.assertEqual(engine.ensure("leaf").content, "decision:present")
        self.assertEqual(calls, {"middle": 2, "leaf": 1})
        self.assertEqual(engine.read("middle").result_revision, middle_state.result_revision)
        self.assertEqual(engine.read("leaf").result_revision, leaf_state.result_revision)

    def test_dirty_branch_is_not_recomputed_until_demanded(self):
        calls = []
        backend = MemoryBackend({"a": "needle one"})
        engine = Engine(backend)
        engine.register_query(match_query())

        def derive(values):
            calls.append(values)
            return values[0]

        engine.register_derived("unused", ("search",), derive)
        backend.replace({"a": "needle two"})
        engine.refresh()
        self.assertEqual(len(calls), 1)
        self.assertTrue(engine.read("unused").dirty)
        self.assertEqual(engine.ensure("unused").content, "a=needle two")
        self.assertEqual(len(calls), 2)

    def test_missing_derived_input_is_rejected(self):
        engine = Engine(MemoryBackend())
        with self.assertRaises((KeyError, ValueError)):
            engine.register_derived("summary", ("does-not-exist",), lambda values: "bad")

    def test_snapshot_defensively_copies_records(self):
        records = {"a": "needle original"}
        snapshot = Snapshot(0, records)
        records["a"] = "changed outside"
        self.assertEqual(snapshot.records["a"], "needle original")
        with self.assertRaises(TypeError):
            snapshot.records["a"] = "cannot mutate"

    def test_published_state_cannot_be_mutated_by_caller(self):
        engine = Engine(MemoryBackend({"a": "needle"}))
        state = engine.register_query(match_query())
        with self.assertRaises((AttributeError, TypeError)):
            state.content = "corrupted"
        self.assertEqual(engine.read("search").content, "a=needle")

    def test_same_revision_with_different_records_is_rejected_and_latched(self):
        backend = MemoryBackend({"a": "needle before"})
        engine = Engine(backend)
        engine.register_query(match_query())
        backend.records["a"] = "needle after"
        with self.assertRaises(ValueError):
            engine.refresh()
        for operation in (lambda: engine.read("search"), lambda: engine.ensure("search"),
                          engine.refresh):
            with self.assertRaises(RuntimeError):
                operation()

    def test_revision_regression_is_rejected(self):
        backend = MemoryBackend({"a": "needle"})
        backend.revision = 5
        engine = Engine(backend)
        engine.register_query(match_query())
        backend.revision = 4
        with self.assertRaises(ValueError):
            engine.refresh()

    def test_refresh_evaluator_failure_is_latched(self):
        backend = MemoryBackend({"a": "needle"})
        engine = Engine(backend)

        def evaluate(key, value):
            if value == "explode":
                raise LookupError("deliberate evaluator failure")
            return value

        engine.register_query(PartitionQuery("fragile", "", evaluate, render))
        backend.replace({"a": "explode"})
        with self.assertRaisesRegex(LookupError, "deliberate evaluator failure"):
            engine.refresh()
        backend.replace({"a": "repaired"})
        with self.assertRaises(RuntimeError):
            engine.refresh()
        with self.assertRaises(RuntimeError):
            engine.register_query(match_query("another"))

    def test_failed_refresh_publishes_no_partial_query_or_partition_state(self):
        backend = MemoryBackend({"a": "old", "b": "old"})
        engine = Engine(backend)
        engine.register_query(PartitionQuery("first", "a", lambda key, value: value, render))

        def fragile(key, value):
            if value == "explode":
                raise ArithmeticError("second query failed")
            return value

        engine.register_query(PartitionQuery("second", "b", fragile, render))
        before_states = dict(engine._states)
        before_fragments = {key: dict(value) for key, value in engine._fragments.items()}
        backend.replace({"a": "changed", "b": "explode"})
        with self.assertRaisesRegex(ArithmeticError, "second query failed"):
            engine.refresh()
        self.assertEqual(engine._states, before_states)
        self.assertEqual(engine._fragments, before_fragments)
        with self.assertRaises(RuntimeError):
            engine.read("first")

    def test_refresh_uses_one_immutable_snapshot_when_backend_advances(self):
        backend = MemoryBackend({"scope/a": "old", "scope/b": "old"})
        engine = Engine(backend)
        advance = []

        def evaluate(key, value):
            if advance:
                advance.pop()
                backend.replace({"scope/a": "later", "scope/b": "later"})
            return value

        engine.register_query(PartitionQuery("query", "scope", evaluate, render))
        backend.replace({"scope/a": "current", "scope/b": "current"})
        current_revision = backend.revision
        advance.append(True)
        engine.refresh()
        self.assertEqual(engine.read("query").content,
                         "scope/a=current\nscope/b=current")
        self.assertEqual(engine.read("query").source_checkpoint, current_revision)
        engine.refresh()
        self.assertEqual(engine.read("query").content, "scope/a=later\nscope/b=later")

    def test_maintenance_modes_have_same_results_with_distinct_evaluation_work(self):
        backend = MemoryBackend({"docs/a": "1", "docs/b": "2", "docs/c": "3",
                                 "other/a": "4"})
        modes = ("full", "affected_full", "incremental")
        calls = {mode: [] for mode in modes}
        engines = {}
        for mode in modes:
            engine = engines[mode] = Engine(backend, mode=mode)

            def evaluate(key, value, mode=mode):
                calls[mode].append(key)
                return value

            for prefix in ("docs", "other"):
                engine.register_query(PartitionQuery(prefix, prefix, evaluate, render))
            calls[mode].clear()
        backend.replace({**backend.records, "docs/a": "changed"})
        for mode, engine in engines.items():
            metrics = engine.refresh()
            self.assertEqual(engine.read("docs").content,
                             "docs/a=changed\ndocs/b=2\ndocs/c=3")
            self.assertEqual(engine.read("other").content, "other/a=4")
            self.assertEqual(metrics["snapshot_records"], 4)
            self.assertEqual(metrics["part_evaluations"], len(calls[mode]))
        self.assertEqual({mode: len(values) for mode, values in calls.items()},
                         {"full": 4, "affected_full": 3, "incremental": 1})

    def test_failed_derived_chain_publishes_no_partial_recomputation(self):
        backend = MemoryBackend({"a": "needle old"})
        engine = Engine(backend)
        engine.register_query(match_query())
        engine.register_derived("middle", ("search",), lambda values: values[0].upper())

        def leaf(values):
            if "NEW" in values[0]:
                raise RuntimeError("derived reducer failed")
            return "final:" + values[0]

        engine.register_derived("leaf", ("middle",), leaf)
        backend.replace({"a": "needle new"})
        engine.refresh()
        before = dict(engine._states)
        with self.assertRaisesRegex(RuntimeError, "derived reducer failed"):
            engine.ensure("leaf")
        self.assertEqual(engine._states, before)
        with self.assertRaises(RuntimeError):
            engine.read("middle")


if __name__ == "__main__":
    unittest.main()
