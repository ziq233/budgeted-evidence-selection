"""Deterministic Markdown section extraction from observed source text."""
from hashlib import sha256
import re

from experiments.concord_demand.projection import scores_for
from experiments.concord_tree_scope_followup_20261111.routing import projectors, tokens
from experiments.concord_tree_scoped_20261106.presentation import render_nodes

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
BUDGET = 2400


def nodes(source, text):
    """Every byte belongs to an original heading or paragraph, in source order."""
    out, stack, paragraph = [], [], []
    prefix = sha256(source.encode()).hexdigest()[:10]
    fence = None

    def add(content, parent):
        identifier = f"n{prefix}_{len(out)}"
        out.append({"id": identifier, "parent": parent, "source": source,
                    "text": content, "refs": []})
        return identifier

    def flush():
        if paragraph:
            content = "".join(paragraph)
            if not content.strip() and out:
                out[-1]["text"] += content
            else:
                add(content, stack[-1][1] if stack else None)
            paragraph.clear()

    for line in text.splitlines(keepends=True):
        boundary = FENCE.match(line)
        if fence:
            paragraph.append(line)
            if boundary and boundary[1][0] == fence[0] and len(boundary[1]) >= len(fence):
                if not line[boundary.end():].strip():
                    fence = None
                    flush()
            continue
        if boundary:
            flush()
            fence = boundary[1]
            paragraph.append(line)
            continue
        heading = HEADING.match(line)
        if heading:
            flush()
            depth = len(heading[1])
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, add(line, stack[-1][1] if stack else None)))
        else:
            paragraph.append(line)
            if not line.strip():
                flush()
    flush()
    if "".join(node["text"] for node in out) != text:
        raise ValueError("Markdown extraction did not preserve the observed bytes")
    return out


def title_only(public, budget):
    """Exact heading match plus lexical passage ranking, with headings kept."""
    entries = public["nodes"]
    by_id = {node["id"]: node for node in entries}
    query = tokens(public["question"])
    heading_match = {}
    for node in entries:
        first = node["text"].splitlines()[0]
        match = HEADING.match(first)
        title = tokens(match[2]) if match else ()
        heading_match[node["id"]] = bool(title) and any(
            query[i:i+len(title)] == title for i in range(len(query)-len(title)+1))
    ranking = scores_for(entries, public["question"])
    costs = {node["id"]: len(render_nodes(public, [node["id"]]).encode()) for node in entries}
    choices = []
    for index, (node, score) in enumerate(zip(entries, ranking)):
        group = []
        cursor = node["id"]
        while cursor is not None:
            group.append(cursor)
            cursor = by_id[cursor]["parent"]
        exact = any(heading_match[key] for key in group)
        if score > 0 or exact:
            choices.append((-int(exact), -score, index, group))
    selected, cost = set(), 0
    for _, _, _, group in sorted(choices):
        added = set(group) - selected
        marginal = sum(costs[key] for key in added)
        if cost + marginal <= budget:
            selected.update(added)
            cost += marginal
    return selected, cost, 0


def choose(question, full_observations, arm):
    public = {"question": question, "nodes": [
        entry for source, text in full_observations.items() for entry in nodes(source, text)]}
    entries = public["nodes"]
    ids = [node["id"] for node in entries]
    size = len(render_nodes(public, ids).encode())
    if size <= BUDGET:
        return None, size, 0
    if arm == "title":
        selected, cost, bindings = title_only(public, BUDGET)
    elif arm == "tree":
        result = projectors()["phrase"](public, BUDGET)
        selected, cost = set(result["selected_ids"]), result["charged_bytes"]
        bindings = sum(map(len, result["bindings"]))
    else:
        raise ValueError("Unknown projection arm")
    by_source = {}
    for source, original in full_observations.items():
        chosen = "".join(n["text"] for n in entries if n["source"] == source and n["id"] in selected)
        by_source[source] = chosen + ("\n[Other passages omitted. Search or read a line range.]"
                                     if chosen != original else "")
    return by_source, cost, bindings
