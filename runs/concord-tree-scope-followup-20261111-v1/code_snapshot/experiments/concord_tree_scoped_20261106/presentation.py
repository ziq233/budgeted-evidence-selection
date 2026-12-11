"""Order the unchanged public node graph as ordinary source documents.

Ordering uses only public source and parent relations. References stay literal
metadata; they neither move a node nor import evidence from another source.
The rendering format is the preceding experiment's raw-node format, so every
metadata and text byte is charged by the caller without an unpriced preface.
"""
from __future__ import annotations

import copy

from experiments.concord_tree_generalization_20261106.selection import validate_public


STYLES = ("document", "original")


def view(public, style="document"):
    """Return an independent public value; only node order may change.

    Source order is first appearance in the input. Root and sibling order is
    their original order within that source. Iterative preorder supports deep
    hierarchies without relying on Python's recursive call limit.
    """
    if style not in STYLES:
        raise ValueError("Unknown public presentation style")
    by_id = validate_public(public)
    if style == "original":
        return copy.deepcopy(public)

    roots = {}
    children = {node_id: [] for node_id in by_id}
    for node in public["nodes"]:
        roots.setdefault(node["source"], [])
        if node["parent"] is None:
            roots[node["source"]].append(node["id"])
        else:
            children[node["parent"]].append(node["id"])

    ordered = []
    for source_roots in roots.values():
        pending = list(reversed(source_roots))
        while pending:
            node_id = pending.pop()
            ordered.append(by_id[node_id])
            pending.extend(reversed(children[node_id]))
    if len(ordered) != len(by_id):
        raise AssertionError("Validated parent graph was not fully traversed")
    return {"question": public["question"], "nodes": copy.deepcopy(ordered)}


def render_nodes(public, ids, style="document"):
    """Order the full graph first, then render only the chosen original nodes.

    Ancestors may be absent from ``ids``. They must still exist in ``public``
    so selection cannot silently change the document's ordering semantics.
    """
    displayed = view(public, style)
    selected = set(ids)
    if not selected <= {node["id"] for node in displayed["nodes"]}:
        raise ValueError("Cannot render unknown evidence")
    return "".join(
        f"[id={node['id']} source={node['source']} parent={node['parent'] or '-'} "
        f"refs={','.join(node['refs']) or '-'}]\n{node['text']}\n\n"
        for node in displayed["nodes"] if node["id"] in selected
    )
