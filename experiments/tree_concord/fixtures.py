"""Hand-specified diagnostic edits, not sampled real commits or scored tasks."""
from textwrap import dedent


def text(value):
    return dedent(value).lstrip("\n")


def cases():
    base = "# start\ndef target(x):\n    return x + 1\n\n# end\ndef other():\n    return 7\n"
    rows = []

    def add(name, before, after, old_span, new_span, category="supported"):
        rows.append(dict(name=name, before=before, after=after,
                         old_span=list(old_span), expected_span=list(new_span) if new_span else None,
                         category=category))

    add("unchanged", base, base, (2, 3), (2, 3))
    add("unrelated_sibling_edit", base, base.replace("return 7", "return 8"), (2, 3), (2, 3))
    add("header_insertion", base, "# inserted\n# another\n" + base, (2, 3), (4, 5))
    add("local_body_edit", base, base.replace("x + 1", "x + 2"), (2, 3), (2, 3))
    add("expanded_body_and_neighbors", base,
        "# new start\ndef target(x):\n    y = x * 2\n    return y + 1\n\n# new end\ndef other():\n    return 8\n",
        (2, 3), (2, 4))
    expanded = "# start\ndef target(x):\n    y = x * 2\n    z = y + 1\n    return z\n\n# end\ndef other():\n    return 7\n"
    add("shrunk_body_and_neighbors", expanded,
        "# new start\ndef target(x):\n    return x\n\n# new end\ndef other():\n    return 8\n",
        (2, 5), (2, 3))
    duplicate = "class A:\n    def target(self):\n        return 1\n\nclass B:\n    def target(self):\n        return 1\n\nVALUE = 0\n"
    add("duplicate_methods_unrelated_change", duplicate, duplicate.replace("VALUE = 0", "VALUE = 1"), (2, 3), (2, 3))
    add("old_copy_in_other_class", duplicate, duplicate.replace("return 1", "return 2", 1), (2, 3), (2, 3))
    add("reordered_duplicate_scopes", duplicate,
        "class B:\n    def target(self):\n        return 1\n\nclass A:\n    def target(self):\n        return 1\n\nVALUE = 1\n",
        (2, 3), (6, 7))
    add("decorator_and_body_change",
        "@cache\ndef target(x):\n    return x + 1\n\nVALUE = 0\n",
        "@trace\ndef target(x):\n    y = x * 2\n    return y + 1\n\nVALUE = 1\n", (1, 3), (1, 4))
    add("nested_function_expansion",
        "def outer():\n    def inner(x):\n        return x + 1\n    return inner\n",
        "def outer():\n    flag = True\n    def inner(x):\n        y = x * 2\n        return y + 1\n    return (flag, inner)\n", (2, 3), (3, 5))
    add("async_definition_change",
        "async def target(x):\n    return x\n",
        "async def target(x):\n    result = await x\n    return result\n", (1, 2), (1, 3))
    add("unicode_and_comments", "def target(x):\n    # 原注释\n    return '旧值'\n",
        "def target(x):\n    # 新注释\n    return '新值'\n", (1, 3), (1, 3))
    add("deleted_target_old_copy_survives", duplicate,
        "class A:\n    pass\n\nclass B:\n    def target(self):\n        return 1\n", (2, 3), None, "reject")
    add("renamed_target", base, base.replace("def target", "def renamed"), (2, 3), None, "reject")
    add("duplicate_same_scope", base, base + "\ndef target(x):\n    return x - 1\n", (2, 3), None, "reject")
    add("syntax_error", base, base.replace("def target(x):", "def target(:"), (2, 3), None, "reject")
    add("partial_function_observation", base, base.replace("x + 1", "x + 2"), (3, 3), None, "unsupported")
    add("conditional_definition", "if True:\n    def target(x):\n        return x\n",
        "if True:\n    def target(x):\n        return x + 1\n", (2, 3), None, "unsupported")
    return rows
