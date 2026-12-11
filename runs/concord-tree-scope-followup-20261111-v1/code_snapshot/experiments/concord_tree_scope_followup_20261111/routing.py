"""Keep the frozen selection kernel and isolate public title routing."""
from collections import defaultdict
from itertools import takewhile
import re
from unittest.mock import patch

from experiments.concord_tree_branch_20261107 import selection as frozen
from experiments.concord_tree_scoped_20261106.selection import project as scoped

ARMS = ("stock", "flat", "unbound", "tree", "phrase")


def tokens(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def common_prefix(sequences):
    return sum(1 for _ in takewhile(lambda words: len(set(words)) == 1, zip(*sequences)))


def section_bindings(public, query):
    """Constrain only explicit section names within a source and parent."""
    parents = {node["parent"] for node in public["nodes"]}
    siblings = defaultdict(list)
    for node in public["nodes"]:
        if node["id"] in parents:
            heading = re.split(r"[.!?\n]", node["text"], maxsplit=1)[0]
            siblings[node["source"], node["parent"]].append((node["id"], tokens(heading)))

    query_words = tokens(query)
    bindings = []
    for (_, parent), group in siblings.items():
        titles = [title for _, title in group]
        if len(titles) < 2 or len(set(titles)) != len(titles) or not all(titles):
            continue
        prefix = common_prefix(titles)
        suffix = common_prefix([title[prefix:][::-1] for title in titles])
        names = [title[prefix:len(title)-suffix] for title in titles]
        matches = []
        for (node_id, _), name in zip(group, names):
            if not name or not any(word.isalpha() for word in name):
                continue
            for start in range(len(query_words)-len(name)+1):
                if query_words[start:start+len(name)] == name:
                    matches.append((start, start+len(name), node_id, name))
        # If one mention contains a shorter name, attribute the mention to the
        # longer section. Disjoint mentions still authorize multiple sections.
        explicit = [(i, name) for start, end, i, name in matches
                    if not any(a <= start and end <= b and b-a > end-start for a, b, _, _ in matches)]
        if explicit:
            bindings.append({"parent": parent, "frame": ["section phrase"],
                             "members": [node_id for node_id, _ in group],
                             "allowed": sorted({node_id for node_id, _ in explicit}),
                             "matched_terms": sorted({" ".join(name) for _, name in explicit})})
    return bindings


def without_binding(_public, _query):
    return []


def projectors():
    def run(mode, binding=None):
        def project(public, budget):
            if binding is None:
                return frozen.project(public, mode, budget)
            # The serial research runner substitutes only the frozen kernel's
            # routing function. Scoring, closure, stopping and charging match.
            with patch.object(frozen, "branch_bindings", binding):
                return frozen.project(public, mode, budget)
        return project

    return {
        "flat": lambda public, budget: scoped(public, "demand_source_refs", budget),
        "unbound": run("branch_rank_refs", without_binding),
        "tree": run("branch_rank_refs"),
        "phrase": run("branch_rank_refs", section_bindings),
    }
