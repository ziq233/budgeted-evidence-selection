"""Public hierarchical documents for a fixed, cross-domain mechanism screen.

This is synthetic evaluation, not a claim of real-world generality. The three
domains have different semantics: configuration inheritance, eligibility with
exceptions, and compatibility plus metered pricing. Questions are natural
prose, not a list of numbered sub-queries. All arms receive the same public
parent relations and explicit document references.

There are 36 base cases: three domains, two independently fixed seeds, two
paired layouts, and sparse/dense/cross-source structures. Each has four current
snapshots. A snapshot contains only a question and public document nodes.
Answers and designated sufficient reference evidence are reconstructed from
that public representation by ``evaluate_public``; they are never selector
inputs. These references are not a claim that every other proof is invalid.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import random
import re


DOMAINS = ("software", "policy", "catalog")
SEEDS = (41, 42)
LAYOUTS = ("concentrated", "ancestor_separated")
STRUCTURES = ("local_sparse", "local_dense", "cross_source")
STATES = ("initial", "parent_changed", "leaf_changed", "unrelated_changed")


def _opaque(domain: str, seed: int, kind: str, key: str) -> str:
    token = hashlib.sha256(f"generalization-v1|{domain}|{seed}|{kind}|{key}".encode()).hexdigest()
    return ("n" if kind == "node" else "d") + token[:12]


def _node(domain, seed, key, parent, source, text, refs=()):
    return {"id": _opaque(domain, seed, "node", key), "parent": parent,
            "source": source, "text": text, "refs": list(refs)}


def _node_id(domain, seed, key):
    return _opaque(domain, seed, "node", key)


def _source(domain, seed, key):
    return "corpus/" + _opaque(domain, seed, "source", key) + ".txt"


def _records(domain, seed):
    """Generate public document facts before choosing question targets."""
    rng = random.Random(f"generalization-facts-v1|{domain}|{seed}")
    names = rng.sample(("Alder", "Birch", "Cedar", "Elm", "Hazel", "Rowan"), 2)
    regions = rng.sample(("Larch", "Maple", "Willow", "Aspen"), 2)
    records = []
    for primary, secondary, region in itertools.product(names, ("standard", "extended"), regions):
        key = "|".join((primary, secondary, region))
        rec = {"key": key, "primary": primary, "secondary": secondary,
               "region": region, "timeout": rng.randrange(35, 116),
               "retries": rng.randrange(2, 8), "minimum": rng.randrange(10, 25),
               "credits": rng.randrange(70, 181), "waiver": bool(rng.randrange(2)),
               "category": rng.choice(("student", "researcher")),
               "connector": rng.choice(("USB-C", "Ethernet", "Serial")),
               "included": rng.randrange(8, 16), "base": rng.randrange(25, 66),
               "rate": rng.randrange(3, 9)}
        rec["months"] = rec["minimum"] - 2 if rec["waiver"] else rec["minimum"] + 2
        rec["quantity"] = rec["included"] + rng.choice((-3, 0, 7))
        records.append(rec)
    return records


def _targets(domain, seed, structure, records):
    rng = random.Random(f"generalization-query-v1|{domain}|{seed}")
    order = list(records)
    rng.shuffle(order)
    return order if structure == "local_dense" else order[:1]


def _question(domain, targets):
    sentences = []
    for i, rec in enumerate(targets):
        label = f"request-{chr(97+i)}"
        if domain == "software":
            sentences.append(
                f'For "{label}", determine the effective timeout_seconds and retry_limit '
                f'for service "relay" in organisation "{rec["primary"]}", '
                f'deployment "{rec["secondary"]}" and region "{rec["region"]}".')
        elif domain == "policy":
            sentences.append(
                f'For "{label}", assess a {rec["category"]} with {rec["months"]} completed '
                f'months of residence for benefit "Learning grant" under programme '
                f'"{rec["primary"]}", track "{rec["secondary"]}" and area "{rec["region"]}".')
        else:
            sentences.append(
                f'For "{label}", quote plan "Orbit" in family "{rec["primary"]}", '
                f'billing option "{rec["secondary"]}" and region "{rec["region"]}" '
                f'for {rec["quantity"]} units using connector "{rec["connector"]}".')
    if domain == "software":
        fields = ("timeout_seconds", "retry_limit")
        instruction = "Report effective inherited settings, with nearer assignments overriding ancestors. Values are decimal integers."
    elif domain == "policy":
        fields = ("eligibility", "credits")
        instruction = "Apply the stated eligibility rule and its exception. Use eligible or ineligible, and report credits as a decimal integer, using 0 for an ineligible applicant."
    else:
        fields = ("availability", "total_price")
        instruction = "Check connector compatibility before pricing. Use available or unavailable; report total_price in integer credits, or none when unavailable."
    keys = [f'"request-{chr(97+i)}.{field}"' for i in range(len(targets)) for field in fields]
    return "\n".join(sentences) + "\n" + instruction + " Return exactly these answer keys: " + ", ".join(keys) + "."


def _texts(domain, rec, state, mutated_key):
    changed = rec["key"] == mutated_key
    if domain == "software":
        timeout = rec["timeout"] + (7 if changed and state == "parent_changed" else 0)
        retries = rec["retries"] + (3 if changed and state == "leaf_changed" else 0)
        return (
            f'Organisation: "{rec["primary"]}". This configuration is inherited down document sections; a nearer assignment overrides an ancestor assignment.',
            f'Deployment: "{rec["secondary"]}". Default retry_limit = 1.',
            f'Region: "{rec["region"]}". timeout_seconds = {timeout}.',
            'Service: "relay".', f'Service override: retry_limit = {retries}.')
    if domain == "policy":
        exception = "waive" if rec["waiver"] else "none"
        if changed and state == "parent_changed":
            exception = "exclude"
        amount = rec["credits"] + (17 if changed and state == "leaf_changed" else 0)
        if exception == "waive":
            clause = f'Exception: a {rec["category"]} qualifies without the residence minimum.'
        elif exception == "exclude":
            clause = f'Exception: a {rec["category"]} is excluded even when the residence minimum is met.'
        else:
            clause = 'Exception: none; the residence minimum applies to every applicant category.'
        return (
            f'Programme: "{rec["primary"]}". Eligibility exceptions in an area override the standard track rule. Ineligible applicants receive 0 credits.',
            f'Track: "{rec["secondary"]}". Standard rule: completed residence must be at least {rec["minimum"]} months.',
            f'Area: "{rec["region"]}". {clause}',
            'Benefit: "Learning grant".', f'Entitlement for an eligible applicant: {amount} credits.')
    connector = "Optical" if changed and state == "parent_changed" else rec["connector"]
    base = rec["base"] + (11 if changed and state == "leaf_changed" else 0)
    return (
        f'Family: "{rec["primary"]}". Orders are available only when the requested connector matches the connector required by their billing region.',
        f'Billing option: "{rec["secondary"]}". Prices are integer credits per order, not per unit.',
        f'Region: "{rec["region"]}". Required connector: "{connector}".',
        'Plan: "Orbit".',
        f'Price: {base} credits includes {rec["included"]} units; each additional unit costs {rec["rate"]} credits. Units within the included allowance do not reduce the base price.')


def _snapshot(domain, seed, layout, structure, state, records, targets):
    nodes = []
    node_map = {}
    cross = structure == "cross_source"
    external_source = _source(domain, seed, "external-values")
    external_root_id = _node_id(domain, seed, "external-root")
    if cross:
        external = _node(domain, seed, "external-root", None, external_source,
                         "Referenced entries. Each entry has effect only where an explicit document link imports it; neighbouring entries are independent.")
        nodes.append(external)
        node_map[external["id"]] = external
    for rec in records:
        root_key = "root|" + rec["primary"]
        middle_key = "middle|" + rec["primary"] + "|" + rec["secondary"]
        parent_key = "parent|" + rec["key"]
        leaf_key = "leaf|" + rec["key"]
        source = _source(domain, seed, rec["primary"])
        root_id = _node_id(domain, seed, root_key)
        middle_id = _node_id(domain, seed, middle_key)
        parent_id = _node_id(domain, seed, parent_key)
        root_text, middle_text, parent_text, leaf_text, value_text = _texts(domain, rec, state, targets[0]["key"])
        # Policy minima are per branch even when a public track contains
        # several areas. Keep that rule with its area instead of incorrectly
        # overwriting a shared track node with a different minimum.
        if domain == "policy":
            track_header, standard_rule = middle_text.split(". ", 1)
            middle_text = track_header + "."
            parent_text = parent_text + " " + standard_rule
        if layout == "concentrated":
            leaf_text = "\n".join((root_text, middle_text, parent_text, leaf_text))
            root_text = "Document container. Individual entries state their complete operative scope."
            middle_text = "Section container. Individual entries state their complete operative scope."
            parent_text = "Subsection container. Individual entries state their complete operative scope."
        for key, parent, text in ((root_key, None, root_text), (middle_key, root_id, middle_text),
                                  (parent_key, middle_id, parent_text)):
            node_id = _node_id(domain, seed, key)
            if node_id not in node_map:
                node = _node(domain, seed, key, parent, source, text)
                nodes.append(node)
                node_map[node_id] = node
            elif node_map[node_id]["text"] != text:
                raise AssertionError("Shared public section has inconsistent facts")
        refs = []
        if cross:
            value_key = "value|" + rec["key"]
            value_id = _node_id(domain, seed, value_key)
            leaf_text += f'\nValue reference: {external_source}#{value_id}. Import only that entry as the local value.'
            refs = [value_id]
            nodes.append(_node(domain, seed, value_key, external_root_id, external_source, value_text))
        else:
            leaf_text += "\n" + value_text
        nodes.append(_node(domain, seed, leaf_key, parent_id, source, leaf_text, refs))
        # These are actual adjacent administrative facts, not hidden labels.
        # They produce a source update with no change to any requested fact.
        audit = 19 if state == "unrelated_changed" and rec["key"] == targets[0]["key"] else 17
        notes = {
            "software": f"Operations note. The deployment audit log is retained for {audit} days. This interval does not set a service timeout or a retry limit.",
            "policy": f"Administration note. The programme committee meets every {audit} days. This schedule does not change applicant eligibility or credit entitlement.",
            "catalog": f"Catalogue maintenance note. The inventory description is reviewed every {audit} days. This schedule does not affect connector compatibility or the quoted price.",
        }
        nodes.append(_node(domain, seed, "note|" + rec["key"], parent_id, source, notes[domain]))
    # Node order is independent of target selection, layout and mutation.
    nodes.sort(key=lambda n: hashlib.sha256(f"node-order|{seed}|{n['id']}".encode()).hexdigest())
    return {"question": _question(domain, targets), "nodes": nodes}


_PATTERNS = {
    "organisation": r'Organisation: "([^"]+)"',
    "deployment": r'Deployment: "([^"]+)"',
    "region": r'Region: "([^"]+)"',
    "service": r'Service: "([^"]+)"',
    "timeout": r'timeout_seconds = (\d+)',
    "programme": r'Programme: "([^"]+)"',
    "track": r'Track: "([^"]+)"',
    "area": r'Area: "([^"]+)"',
    "benefit": r'Benefit: "([^"]+)"',
    "minimum": r'completed residence must be at least (\d+) months',
    "credits": r'Entitlement for an eligible applicant: (\d+) credits',
    "family": r'Family: "([^"]+)"',
    "billing": r'Billing option: "([^"]+)"',
    "connector": r'Required connector: "([^"]+)"',
    "plan": r'Plan: "([^"]+)"',
    "base": r'Price: (\d+) credits includes',
    "included": r'credits includes (\d+) units',
    "rate": r'each additional unit costs (\d+) credits',
}


def _fields(text):
    values = {}
    for name, pattern in _PATTERNS.items():
        matches = re.findall(pattern, text)
        if matches:
            if len(set(matches)) != 1:
                raise ValueError("Ambiguous public field: " + name)
            values[name] = matches[-1]
    defaults = re.findall(r'Default retry_limit = (\d+)', text)
    overrides = re.findall(r'Service override: retry_limit = (\d+)', text)
    if len(set(defaults)) > 1 or len(set(overrides)) > 1:
        raise ValueError("Ambiguous default or service retry assignment")
    if defaults or overrides:
        values["retries"] = (overrides or defaults)[-1]
    excluded = re.search(r'Exception: a (student|researcher) is excluded', text)
    waived = re.search(r'Exception: a (student|researcher) qualifies without', text)
    if excluded:
        values["exception"] = "exclude:" + excluded.group(1)
    elif waived:
        values["exception"] = "waive:" + waived.group(1)
    elif "Exception: none;" in text:
        values["exception"] = "none"
    return values


def _requests(question, domain):
    if domain == "software":
        pattern = r'For "([^"]+)", determine the effective timeout_seconds and retry_limit for service "([^"]+)" in organisation "([^"]+)", deployment "([^"]+)" and region "([^"]+)"\.'
        names = ("label", "service", "organisation", "deployment", "region")
    elif domain == "policy":
        pattern = r'For "([^"]+)", assess a (student|researcher) with (\d+) completed months of residence for benefit "([^"]+)" under programme "([^"]+)", track "([^"]+)" and area "([^"]+)"\.'
        names = ("label", "category", "months", "benefit", "programme", "track", "area")
    else:
        pattern = r'For "([^"]+)", quote plan "([^"]+)" in family "([^"]+)", billing option "([^"]+)" and region "([^"]+)" for (\d+) units using connector "([^"]+)"\.'
        names = ("label", "plan", "family", "billing", "region", "quantity", "requested_connector")
    found = [dict(zip(names, match)) for match in re.findall(pattern, question)]
    if not found or len({request["label"] for request in found}) != len(found):
        raise ValueError("Public question has no unambiguous requests")
    return found


def _validate_public(public):
    if set(public) != {"question", "nodes"} or not isinstance(public["question"], str):
        raise ValueError("Unexpected public fixture schema")
    nodes = public["nodes"]
    by_id = {node["id"]: node for node in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("Duplicate node identifier")
    for node in nodes:
        if set(node) != {"id", "parent", "source", "text", "refs"}:
            raise ValueError("Unexpected public node schema")
        if node["parent"] is not None:
            if node["parent"] not in by_id:
                raise ValueError("Missing public parent")
            if by_id[node["parent"]]["source"] != node["source"]:
                raise ValueError("Hierarchy crosses a source without an explicit reference")
        for ref in node["refs"]:
            if ref not in by_id or f"{by_id[ref]['source']}#{ref}" not in node["text"]:
                raise ValueError("Reference is absent from public text")
        seen, cursor = set(), node
        while cursor is not None:
            if cursor["id"] in seen:
                raise ValueError("Cyclic document hierarchy")
            seen.add(cursor["id"])
            cursor = by_id.get(cursor["parent"])
    return by_id


def evaluate_public(public: dict, domain: str, structure: str | None = None) -> dict:
    """Recompute answers and a sufficient reference certificate from public text.

    This controlled-language interpreter is evaluation-only. It is not a
    selector, a deployed natural-language solver, or a unique-proof test.
    ``structure`` is accepted for caller convenience and is never consulted
    to infer answers or relations.
    """
    if domain not in DOMAINS:
        raise ValueError("Unknown public document domain")
    by_id = _validate_public(public)
    scopes = {
        "software": ("organisation", "deployment", "region", "service"),
        "policy": ("programme", "track", "area", "benefit"),
        "catalog": ("family", "billing", "region", "plan"),
    }[domain]
    terminal = scopes[-1]
    records = []
    for node in public["nodes"]:
        if terminal not in _fields(node["text"]):
            continue
        chain, cursor = [], node
        while cursor is not None:
            chain.append(cursor)
            cursor = by_id.get(cursor["parent"])
        chain.reverse()
        fields, origins = {}, {}
        for part in chain:
            for name, value in _fields(part["text"]).items():
                fields[name] = value
                origins[name] = part["id"]
        for ref in node["refs"]:
            for name, value in _fields(by_id[ref]["text"]).items():
                fields[name] = value
                origins[name] = ref
        records.append((node, fields, origins))
    answers, required = {}, set()
    for query in _requests(public["question"], domain):
        matches = [record for record in records if all(record[1].get(key) == query[key] for key in scopes)]
        if len(matches) != 1:
            raise ValueError("Public request does not identify exactly one record")
        node, fields, origins = matches[0]
        needed = set(scopes)
        label = query["label"]
        if domain == "software":
            needed.update(("timeout", "retries"))
            answers[label + ".timeout_seconds"] = fields["timeout"]
            answers[label + ".retry_limit"] = fields["retries"]
        elif domain == "policy":
            needed.update(("exception",))
            exception = fields["exception"]
            if exception == "exclude:" + query["category"]:
                eligible = False
            elif exception == "waive:" + query["category"]:
                eligible = True
            else:
                needed.add("minimum")
                eligible = int(query["months"]) >= int(fields["minimum"])
            answers[label + ".eligibility"] = "eligible" if eligible else "ineligible"
            if eligible:
                needed.add("credits")
            answers[label + ".credits"] = fields["credits"] if eligible else "0"
        else:
            needed.add("connector")
            available = fields["connector"] == query["requested_connector"]
            answers[label + ".availability"] = "available" if available else "unavailable"
            if available:
                needed.update(("base", "included", "rate"))
                price = int(fields["base"]) + max(0, int(query["quantity"]) - int(fields["included"])) * int(fields["rate"])
                answers[label + ".total_price"] = str(price)
            else:
                answers[label + ".total_price"] = "none"
        required.update(origins[name] for name in needed)
        # The public local link establishes where an imported fact applies.
        if node["refs"] and any(origins[name] in node["refs"] for name in needed):
            required.add(node["id"])
    return {"answers": answers, "required_ids": sorted(required)}


def make_case(domain: str, seed: int, layout: str, structure: str) -> dict:
    if domain not in DOMAINS or seed not in SEEDS or layout not in LAYOUTS or structure not in STRUCTURES:
        raise ValueError("Case is outside the frozen generalization design")
    records = _records(domain, seed)
    targets = _targets(domain, seed, structure, records)
    snapshots = {state: _snapshot(domain, seed, layout, structure, state, records, targets) for state in STATES}
    evaluator = {state: evaluate_public(public, domain, structure) for state, public in snapshots.items()}
    initial = evaluator["initial"]["answers"]
    if evaluator["parent_changed"]["answers"] == initial or evaluator["leaf_changed"]["answers"] == initial:
        raise AssertionError("Relevant update did not change the public answer")
    if evaluator["unrelated_changed"]["answers"] != initial:
        raise AssertionError("Unrelated administrative update changed an answer")
    return {"id": f"generalization-{domain}-{structure}-{layout}-s{seed}",
            "domain": domain, "seed": seed, "layout": layout, "structure": structure,
            "snapshots": snapshots, "evaluator": evaluator}


def build_suite() -> list[dict]:
    return [make_case(domain, seed, layout, structure)
            for domain, seed, layout, structure in itertools.product(DOMAINS, SEEDS, LAYOUTS, STRUCTURES)]


def public_snapshot(case: dict, state: str = "initial") -> dict:
    """Copy only the registered public boundary; ignore all evaluator labels."""
    if state not in STATES:
        raise ValueError("Unknown public snapshot")
    return copy.deepcopy(case["snapshots"][state])
