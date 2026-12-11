"""Keep branch grouping while removing the public-document extensions."""

from unittest.mock import patch

from experiments.concord_tree_branch_20261107 import selection
from experiments.concord_tree_scope_followup_20261111.routing import section_bindings

from . import simplified


def bind_observed_headings(public, query):
    # The first line is a generated locator. Binding needs the original title.
    nodes = [{**node, "text": node["text"].partition("\n")[2]} for node in public["nodes"]]
    return section_bindings({**public, "nodes": nodes}, query)


class Projection(simplified.Projection):
    def __init__(self, arm, task, revision, workspace):
        self.tree = arm == "tree"
        super().__init__("simplified" if self.tree else arm, task, revision, workspace)

    def __call__(self, messages, **kwargs):
        if not self.tree:
            return super().__call__(messages, **kwargs)

        chosen = None

        def select(public, _flat_mode, budget):
            nonlocal chosen
            with patch.object(selection, "branch_bindings", bind_observed_headings):
                chosen = selection.project(public, "branch_rank_refs", budget)
            return chosen

        # The serial runner shares the archived policy and replaces its selector.
        with patch.object(simplified, "project", select):
            sent = super().__call__(messages, **kwargs)

        record = self.records[-1]
        if record["changed_projection"]:
            record.update(
                bindings=sum(map(len, chosen["bindings"])),
                branch_exclusions=sum(map(len, chosen["excluded_anchors"])),
                grouped_selections=sum(any(node != entry["anchor"] for node in entry["added"])
                                       for entry in chosen["trace"]),
            )
        return sent
