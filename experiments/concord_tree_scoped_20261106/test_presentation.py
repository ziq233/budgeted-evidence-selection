"""Offline checks for common, label-free document ordering."""
import copy
import unittest

from experiments.concord_tree_generalization_20261106.selection import render_nodes as original_render
from .presentation import render_nodes, view


def node(node_id, parent=None, source="a", text=None, refs=None):
    return {"id": node_id, "parent": parent, "source": source,
            "text": node_id if text is None else text, "refs": [] if refs is None else refs}


def public(nodes):
    return {"question": "Read the applicable public rules.", "nodes": nodes}


class PresentationTests(unittest.TestCase):
    def test_sources_and_siblings_keep_first_original_order(self):
        value = public([
            node("a-child-2", "a-root"), node("b-child", "b-root", "b"),
            node("a-child-1", "a-root"), node("a-second-root"),
            node("a-root"), node("b-root", source="b"),
            node("a-grandchild", "a-child-2"),
        ])
        result = view(value)
        self.assertEqual([n["id"] for n in result["nodes"]],
                         ["a-second-root", "a-root", "a-child-2", "a-grandchild", "a-child-1", "b-root", "b-child"])
        self.assertEqual(view(result), result)
        self.assertEqual({n["id"]: n for n in result["nodes"]}, {n["id"]: n for n in value["nodes"]})

    def test_original_style_and_result_are_independent_values(self):
        value = public([node("child", "parent"), node("parent")])
        before = copy.deepcopy(value)
        self.assertEqual(view(value, "original"), value)
        reordered = view(value)
        reordered["nodes"][0]["text"] = "changed result"
        reordered["nodes"][0]["refs"].append("changed result")
        original = view(value, "original")
        original["nodes"][0]["text"] = "changed result"
        self.assertEqual(value, before)
        with self.assertRaises(ValueError):
            view(value, "unspecified")

    def test_deep_parent_preorder_does_not_recurse(self):
        count = 1600
        nodes = [node(str(i), None if i == 0 else str(i - 1)) for i in reversed(range(count))]
        result = view(public(nodes))
        self.assertEqual([n["id"] for n in result["nodes"]], list(map(str, range(count))))

    def test_cross_source_references_do_not_change_tree_order(self):
        value = public([
            node("b", source="second", text="See a", refs=["a"]),
            node("a", source="first", text="See b", refs=["b"]),
        ])
        self.assertEqual(view(value), value)
        self.assertIn("refs=a", render_nodes(value, ["b"]))
        self.assertNotIn("[id=a ", render_nodes(value, ["b"]))

    def test_filtering_keeps_full_graph_order_when_ancestors_omitted(self):
        value = public([node("late-grandchild", "right"), node("left", "root"),
                        node("right", "root"), node("root"), node("early-grandchild", "left")])
        raw = render_nodes(value, ["late-grandchild", "early-grandchild"])
        self.assertLess(raw.index("[id=early-grandchild "), raw.index("[id=late-grandchild "))
        self.assertNotIn("[id=root ", raw)
        self.assertNotIn("[id=left ", raw)
        self.assertIn("parent=left", raw)
        self.assertEqual(raw, original_render(view(value), ["late-grandchild", "early-grandchild"]))
        self.assertEqual(render_nodes(value, ["late-grandchild", "early-grandchild"], "original"),
                         original_render(value, ["late-grandchild", "early-grandchild"]))

    def test_metadata_and_unicode_bytes_use_unchanged_renderer(self):
        value = public([node("子", "父", "目录/文本", "中文内容\n原样保留。"),
                        node("父", source="目录/文本", text="公开规则")])
        ids = [n["id"] for n in value["nodes"]]
        rendered = render_nodes(value, ids)
        self.assertEqual(rendered, original_render(view(value), ids))
        self.assertGreater(len(rendered.encode("utf-8")), len(rendered))
        self.assertEqual(len(rendered.encode()), sum(len(render_nodes(value, [i]).encode()) for i in ids))
        self.assertEqual(render_nodes(value, []), "")
        with self.assertRaises(ValueError):
            render_nodes(value, ["missing"])

    def test_malformed_graphs_raise_even_if_selected_nodes_hide_the_error(self):
        invalid = [
            public([node("orphan", "missing")]),
            public([node("a", "b"), node("b", "a")]),
            public([node("a", "a")]),
            public([node("a", "b"), node("b", source="other")]),
            public([node("a"), node("a")]),
            public([node("a", text="See missing", refs=["missing"])]),
            {**public([node("a")]), "evaluator": {"answers": {"private": "label"}}},
        ]
        for value in invalid:
            for style in ("document", "original"):
                with self.subTest(value=value, style=style), self.assertRaises(ValueError):
                    render_nodes(value, [], style)


if __name__ == "__main__":
    unittest.main()
