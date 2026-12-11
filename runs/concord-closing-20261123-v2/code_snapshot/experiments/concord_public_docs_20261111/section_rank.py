"""Add observed section ownership to the frozen paragraph ranker."""

from collections import Counter, defaultdict
import re
from unittest.mock import patch

from experiments.concord_tree_generalization_20261106.selection import project as flat_project, render_nodes
from experiments.concord_tree_scope_followup_20261111.routing import tokens

from . import markdown, simplified


QUOTED = re.compile(r'`([^`\n]+)`|"([^"\n]+)"|“([^”\n]+)”')


def explicit_sections(public):
    parents = {node["parent"] for node in public["nodes"]}
    siblings = defaultdict(dict)
    for node in public["nodes"]:
        if node["id"] in parents:
            _, _, body = node["text"].partition("\n")
            heading = markdown.HEADING.match(body.split("\n", 1)[0])
            if heading:
                siblings[node["source"], node["parent"]][node["id"]] = tokens(heading[2])

    question = public["question"]
    terms = tokens(question)
    quoted = {tokens(next(part for part in match.groups() if part is not None)) for match in QUOTED.finditer(question)}
    counts = Counter(title for group in siblings.values() for title in group.values())
    for group in siblings.values():
        if len(group) < 2:
            continue
        matches = [key for key, title in group.items() if title and counts[title] == 1 and (
            title in quoted or (len(title) > 1 and any(
                terms[start:start + len(title)] == title for start in range(len(terms) - len(title) + 1))))]
        if len(matches) == 1:
            yield set(group), matches[0]


def project(public, mode, budget):
    scopes = list(explicit_sections(public))
    if not scopes:
        return flat_project(public, mode, budget)

    parents = {node["id"]: node["parent"] for node in public["nodes"]}
    ranked = flat_project(public, mode, len(render_nodes(public, parents).encode()))["trace"]
    order = [entry["anchor"] for entry in ranked]
    costs = {entry["anchor"]: entry["incremental_bytes"] for entry in ranked}
    paths = {}
    for anchor in order:
        path, cursor = set(), anchor
        while cursor is not None:
            path.add(cursor)
            cursor = parents[cursor]
        paths[anchor] = path

    # Give the named sibling precedence only over competitors under that parent.
    # Other candidates keep their slots, and every candidate stays eligible.
    for siblings, preferred in scopes:
        slots = [index for index, anchor in enumerate(order) if paths[anchor] & siblings]
        preferred_order = sorted((order[index] for index in slots), key=lambda anchor: preferred not in paths[anchor])
        for index, anchor in zip(slots, preferred_order, strict=True):
            order[index] = anchor

    headings = {preferred for _, preferred in scopes}
    for heading in headings - costs.keys():
        costs[heading] = len(render_nodes(public, [heading]).encode())
    used, selected, paired = 0, set(), 0
    for anchor in order:
        matched = headings & paths[anchor]
        added = ({anchor} | matched) - selected
        charge = sum(costs[node] for node in added)
        if added and used + charge <= budget:
            used += charge
            selected.update(added)
            paired += bool(matched - {anchor})
    rendered = render_nodes(public, selected)
    if used != len(rendered.encode()) or used > budget:
        raise AssertionError("Section evidence byte count differs from the projection")
    return {"selected_ids": [node for node in parents if node in selected], "rendered": rendered,
            "charged_bytes": used, "bindings": len(scopes), "section_pairs": paired}


class Projection(simplified.Projection):
    def __init__(self, arm, task, revision, workspace):
        self.section_rank = arm == "section_rank"
        super().__init__("simplified" if self.section_rank else arm, task, revision, workspace)

    def __call__(self, messages, **kwargs):
        if not self.section_rank:
            return super().__call__(messages, **kwargs)

        selected = None

        def choose(public, mode, budget):
            nonlocal selected
            selected = project(public, mode, budget)
            return selected

        with patch.object(simplified, "project", choose):
            sent = super().__call__(messages, **kwargs)
        if self.records[-1]["changed_projection"]:
            self.records[-1].update(bindings=selected.get("bindings", 0), section_pairs=selected.get("section_pairs", 0))
        return sent
