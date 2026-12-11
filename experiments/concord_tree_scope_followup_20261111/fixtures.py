"""Frozen document families with current-snapshot questions and independent labels."""
from itertools import product
import random

KINDS = ("quota", "price", "dispatch")
STATES = ("parent_changed", "leaf_changed", "unrelated_changed")
NAMES = ("Cobalt Harbor", "Copper Ridge", "Silver Grove", "Jade Valley", "Amber Point",
         "Crimson Meadow", "Ivory Shore", "Violet Pass", "Opal Creek", "Golden Plain")
FAMILIES = 20
FIELDS = {
    "quota": ("Maximum policy quota", "Requested quota", "Approved quota"),
    "price": ("Handling fee", "Base amount", "Total charge"),
    "dispatch": ("Opens at minute", "Prerequisite ready at minute", "Earliest dispatch minute"),
}
RULES = {
    "quota": "The approved quota is the smaller of the requested quota and the maximum policy quota for the applicable section.",
    "price": "The total charge is the base amount plus the handling fee for the applicable section.",
    "dispatch": "The earliest dispatch minute is the later of the section opening and the prerequisite ready minute.",
}


def split(kind, family):
    # Hold out both source layouts per operation, plus one alias and one
    # direct-lookup family. No test family was in the earlier development grid.
    test = (7, 18) if kind == "price" else (8, 19)
    validation = (8, 9, 17, 19) if kind == "price" else (7, 9, 17, 18)
    if family in test:
        return "test"
    return "validation" if family in validation else "development"


def heading(name, style):
    return (f"Operating desk {name}", f"{name} district", f"Records for {name} desk")[style]


def case_for(kind, family):
    rng = random.Random(f"scope-followup-v1/{kind}/{family}")
    group = split(kind, family)
    names = rng.sample(NAMES, 5)
    target = rng.randrange(len(names))
    focus = names[target]
    alias = f"counter-{rng.randrange(200, 990)}"
    cross = (family + KINDS.index(kind)) % 2 == 0
    direct = family % 5 == 4 and kind == "dispatch"
    handoff = family % 3 != 0
    style = (family + KINDS.index(kind)) % 3
    fact, item, result = FIELDS[kind]
    section_style = "prefix" if style == 0 else "suffix" if style == 1 else "both"
    questions = (
        f"For express service at {focus}, report the {result.lower()}.",
        f"Using the {focus} district policy, what is the {result.lower()} for express service?",
        f"Find the express service {result.lower()} under the desk called {focus}.",
    )
    question = questions[style]
    if family % 7 == 0:
        question = f"For express service at the desk identified as {alias}, report the {result.lower()}."
    if direct:
        question = f"At {focus}, when is the express service prerequisite ready? Report its minute."
    question += '\nUse a bare decimal integer string. Return exactly these answer keys: "value".'
    amounts = [(rng.randrange(12, 25), rng.randrange(26, 43)) for _ in names]
    if kind == "dispatch":
        amounts = [(b, a) for a, b in amounts]
    roots = ("corpus/operating-manual.txt", "corpus/dispatch-register.txt")
    snapshots, evaluator = {}, {}

    for state in ("initial", *STATES):
        nodes = []
        def add(key, text, parent=None, source=roots[0], refs=()):
            nodes.append({"id": key, "text": text, "parent": parent, "source": source, "refs": list(refs)})

        add("manual", "Operating manual. " + RULES[kind])
        if cross:
            add("register", "Service register. Each entry is linked from the operating manual.", source=roots[1])
        for i, name in enumerate(names):
            branch, leaf, ref = f"section{i}", f"express{i}", f"record{i}"
            parent_value, leaf_value = amounts[i]
            if i == target and state == "parent_changed":
                parent_value += 3
            if i == target and state == "leaf_changed":
                # Make the leaf the binding input for min/max after the edit.
                leaf_value = parent_value - 2 if kind == "quota" else parent_value + 2 if kind == "dispatch" else leaf_value + 5
            label = alias if i == target else f"desk-{i+1}"
            add(branch, f"{heading(name, style)}. {fact}: {parent_value}. Service alias: {label}.", "manual")
            neighbor = names[(i+1) % len(names)]
            note = (f" Handoff requests arriving from {neighbor} use a separate transfer procedure."
                    if handoff else "")
            if cross:
                add(leaf, f"Express service. Use record {ref} for its {item.lower()}." + note, branch, refs=(ref,))
                add(ref, f"{item}: {leaf_value}. Express service lookup entry.", "register", roots[1])
            else:
                add(leaf, f"Express service. {item}: {leaf_value}." + note, branch)
            for j, service in enumerate(("standard", "overnight", "on demand", "return")):
                add(f"extra{i}_{j}", f"{service.title()} service. {item}: {leaf_value+j+3}. "
                    f"Review the {fact.lower()} before scheduling any {service} service.", branch)
            if i == target:
                value = (leaf_value if direct else
                         min(parent_value, leaf_value) if kind == "quota" else
                         parent_value + leaf_value if kind == "price" else max(parent_value, leaf_value))
                needed = [leaf]
                if cross:
                    needed.append(ref)
                if not direct:
                    needed.extend(("manual", branch))
                evaluator[state] = {"answers": {"value": str(value)}, "required_ids": needed}
        revision = "Revised footer: archive in the spring." if state == "unrelated_changed" else "Archive footer: review in the winter."
        add("admin", revision)
        snapshots[state] = {"question": question, "nodes": nodes}

    base = evaluator["initial"]["answers"]
    assert (base == evaluator["parent_changed"]["answers"]) == direct
    assert base != evaluator["leaf_changed"]["answers"]
    assert base == evaluator["unrelated_changed"]["answers"]
    return {"id": f"scope-{kind}-{family:02d}", "domain": kind, "split": group,
            "layout": section_style, "question_style": "direct" if direct else "alias" if family % 7 == 0 else "title",
            "structure": "cross_source" if cross else "local_sparse", "family": family, "handoff": handoff,
            "snapshots": snapshots, "evaluator": evaluator}


def cases():
    return [case_for(kind, family) for kind, family in product(KINDS, range(FAMILIES))]
