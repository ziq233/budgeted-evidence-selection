"""Explicit same-file Python symbol selectors, with flat and tree indexes.

The contract is the current definition at a fixed lexical path, NOT the identity
of a function through renames or the validity of its derived conclusions.
Only complete definition observations are accepted. Errors are never repaired
by guessing, widening the selection, or returning old text.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field


class SelectionError(ValueError):
    pass


Key = tuple[str, str]
Scope = tuple[Key, ...]
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Node:
    key: Key
    start: int
    end: int
    children: dict[Key, list[Node]] = field(default_factory=dict)


@dataclass(frozen=True)
class Selection:
    text: str
    start: int
    end: int
    lookups: int


class Structure:
    def __init__(self, text: str):
        # SyntaxError deliberately propagates to the caller.
        parsed = ast.parse(text)
        self.lines = text.splitlines(keepends=True)
        self.root = Node(("module", ""), 1, len(self.lines))
        self.flat: dict[Scope, list[Node]] = {}
        self.node_count = 0
        self._build(parsed, self.root, ())

    def _build(self, parsed: ast.AST, parent: Node, scope: Scope) -> None:
        for item in parsed.body:
            if not isinstance(item, DEFINITIONS):
                if any(isinstance(x, DEFINITIONS) for x in ast.walk(item)):
                    raise SelectionError("definitions inside control-flow statements are unsupported")
                continue
            kind = type(item).__name__
            key = (kind, item.name)
            start = min([item.lineno] + [d.lineno for d in item.decorator_list])
            node = Node(key, start, item.end_lineno)
            parent.children.setdefault(key, []).append(node)
            child_scope = scope + (key,)
            self.flat.setdefault(child_scope, []).append(node)
            self.node_count += 1
            self._build(item, node, child_scope)

    def capture(self, start: int, end: int) -> Scope:
        matches = [(scope, node) for scope, nodes in self.flat.items()
                   for node in nodes if (node.start, node.end) == (start, end)]
        if len(matches) != 1:
            raise SelectionError("observation must exactly cover one complete definition")
        scope, _ = matches[0]
        # Ambiguity at any ancestor matters, even if the final child is unique.
        self.select(scope, "flat")
        return scope

    def select(self, scope: Scope, method: str) -> Selection:
        if not scope:
            raise SelectionError("empty selector")
        if method == "flat":
            node = self.root
            for depth in range(1, len(scope) + 1):
                nodes = self.flat.get(scope[:depth], [])
                if len(nodes) != 1:
                    raise SelectionError("missing or ambiguous lexical path")
                node = nodes[0]
        elif method == "tree":
            node = self.root
            for key in scope:
                nodes = node.children.get(key, [])
                if len(nodes) != 1:
                    raise SelectionError("missing or ambiguous lexical path")
                node = nodes[0]
        else:
            raise ValueError(f"unknown method: {method}")
        text = "".join(self.lines[node.start - 1:node.end])
        return Selection(text, node.start, node.end, len(scope))
