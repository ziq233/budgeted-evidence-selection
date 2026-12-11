from __future__ import annotations

from dataclasses import dataclass
import hashlib
import heapq
import math
import re


def words(text):
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


@dataclass
class Node:
    id: str
    terms: set[str]
    children: tuple
    leaf: dict | None = None


class EvidenceIndex:
    """A version-bound text index; tree and flat implement exact same top-k.

    The tree upper bound is the sum of query weights present anywhere in the
    subtree. It can prune local comparisons but cannot add semantic information.
    No text is summarized, evaluated, or executed.
    """
    def __init__(self, sources, lines_per_chunk=24):
        if lines_per_chunk <= 0 or not sources:
            raise ValueError("invalid index configuration")
        self.sources = dict(sources)
        self.leaves = {}
        self.roots = []
        self.versions = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in sources.items()}
        for path, text in sorted(sources.items()):
            lines = text.splitlines(keepends=True)
            children = []
            for start in range(0, len(lines), lines_per_chunk):
                end = min(start + lines_per_chunk, len(lines))
                identity = f"{path}#L{start+1}-{end}"
                leaf = {"id": identity, "source": path, "version": self.versions[path],
                        "start": start + 1, "end": end, "text": "".join(lines[start:end])}
                self.leaves[identity] = leaf
                children.append(Node(identity, words(path + "\n" + leaf["text"]), (), leaf))
            if not children:
                raise ValueError("empty sources are unsupported in this experiment")
            generation = 0
            while len(children) > 1:
                parents = []
                for offset in range(0, len(children), 4):
                    group = tuple(children[offset:offset+4])
                    parents.append(Node(f"{path}/g{generation}/{offset}", set().union(*(n.terms for n in group)), group))
                children = parents
                generation += 1
            self.roots.extend(children)
        n = len(self.leaves)
        self.weights = {}
        for leaf in self.leaves.values():
            for token in words(leaf["source"] + "\n" + leaf["text"]):
                self.weights[token] = self.weights.get(token, 0) + 1
        self.weights = {term: math.log(1 + n/count) for term, count in self.weights.items()}

    def catalog(self):
        return [{"source": name, "version": self.versions[name],
                 "lines": len(text.splitlines()), "chunks": sum(x["source"] == name for x in self.leaves.values())}
                for name, text in sorted(self.sources.items())]

    def search(self, query, method="flat", k=3):
        if not isinstance(query, str) or not query.strip() or not 1 <= k <= 6:
            raise ValueError("query must be nonempty and k must be 1..6")
        query_words = words(query)
        comparisons = 0

        def score(terms):
            return sum(self.weights.get(t, 0) for t in sorted(query_words & terms))

        if method == "flat":
            matches = []
            for leaf in self.leaves.values():
                comparisons += 1
                value = score(words(leaf["source"] + "\n" + leaf["text"]))
                if value > 0:
                    matches.append((value, leaf["id"]))
        elif method == "tree":
            queue = [(-score(n.terms), n.id, n) for n in self.roots]
            heapq.heapify(queue)
            matches = []
            threshold = 0.0
            while queue:
                neg, _, node = heapq.heappop(queue)
                upper = -neg
                if upper < threshold or upper <= 0:
                    break
                if node.leaf is not None:
                    comparisons += 1
                    matches.append((upper, node.leaf["id"]))
                    if len(matches) >= k:
                        threshold = sorted((x[0] for x in matches), reverse=True)[k-1]
                else:
                    for child in node.children:
                        heapq.heappush(queue, (-score(child.terms), child.id, child))
        else:
            raise ValueError("unknown search method")
        matches.sort(key=lambda item: (-item[0], item[1]))
        return [self.leaves[key] for _, key in matches[:k]], comparisons

    def read(self, ids):
        if not isinstance(ids, list) or not 1 <= len(ids) <= 6 or any(type(x) is not str for x in ids):
            raise ValueError("ids must contain 1..6 exact chunk IDs")
        return [self.leaves[key] for key in ids]
