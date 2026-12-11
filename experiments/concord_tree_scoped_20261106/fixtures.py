"""Independent held-out public documents for scoped evidence selection.

The frozen design is 3 domains x 2 new seeds x 2 paired layouts x 3 structures,
with four snapshots per case. It changes the public reasoning operations as
well as wording: inherited overrides under a hard ceiling, a conjunction with
a partial waiver, and compatible whole-pack ordering. It is still a synthetic
controlled-language screen, not evidence of natural-document generalization.

No selector is imported or inspected. Every method sees identical nodes,
source links, explicit references and document preorder. All answer labels are
derived from public text by an evaluation-only interpreter. A required_ids set
is one sufficient reference certificate, not a unique proof requirement.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import random
import re


DOMAINS = ("software", "policy", "catalog")
SEEDS = (61, 62)
LAYOUTS = ("concentrated", "ancestor_separated")
STRUCTURES = ("local_sparse", "local_dense", "cross_source")
STATES = ("initial", "parent_changed", "leaf_changed", "unrelated_changed")


def _identifier(domain, seed, kind, key):
    raw = f"scoped-heldout-v1|{domain}|{seed}|{kind}|{key}"
    return ("n" if kind == "node" else "d") + hashlib.sha256(raw.encode()).hexdigest()[:12]


def _source(domain, seed, key):
    return "corpus/" + _identifier(domain, seed, "source", key) + ".txt"


def _node(domain, seed, key, parent, source, text, refs=()):
    return {"id": _identifier(domain, seed, "node", key), "parent": parent,
            "source": source, "text": text, "refs": list(refs)}


def _records(domain, seed):
    rng = random.Random(f"scoped-heldout-facts|{domain}|{seed}")
    names = rng.sample(("Juniper", "Kestrel", "Linden", "Marlow", "Orchid", "Plover"), 2)
    sites = rng.sample(("Harbour", "Ridge", "Valley", "Meadow"), 2)
    records = []
    for pindex, primary in enumerate(names):
        for sindex, secondary in enumerate(("standard", "extended")):
            # These are actual shared environment defaults, generated before
            # choosing a question target and identical across its two sites.
            inherited_timeout = rng.randrange(155, 191)
            inherited_retries = rng.randrange(1, 4)
            for rindex, site in enumerate(sites):
                ceiling = rng.randrange(45, 91)
                income_ceiling = rng.randrange(25, 40) * 1000
                minimum = rng.randrange(10, 19)
                waiver = bool((pindex + sindex + rindex + seed) % 2)
                scheduled = rng.randrange(80, 151)
                record = {
                    "key": "|".join((primary, secondary, site)),
                    "primary": primary, "secondary": secondary, "site": site,
                    "inherited_timeout": inherited_timeout, "inherited_retries": inherited_retries,
                    "ceiling": ceiling,
                    "local_timeout": ceiling + 20 if (pindex + rindex) % 2 else None,
                    "local_retries": rng.randrange(3, 8),
                    "income_ceiling": income_ceiling, "minimum": minimum, "waiver": waiver,
                    "income": income_ceiling + 2000 if waiver else income_ceiling - 2000,
                    "months": minimum + 2, "scheduled": scheduled, "award_cap": scheduled + 40,
                    "connector": rng.choice(("USB-C", "Ethernet", "Serial")),
                    "pack_size": rng.randrange(4, 10), "pack_price": rng.randrange(20, 51),
                    "handling": rng.randrange(5, 16), "quantity": rng.randrange(11, 30),
                }
                records.append(record)
    return records


def _targets(domain, seed, structure, records):
    order = list(records)
    random.Random(f"scoped-heldout-targets|{domain}|{seed}").shuffle(order)
    return order if structure == "local_dense" else order[:1]


def _question(domain, seed, targets):
    sentences = []
    for index, r in enumerate(targets):
        label = f"request-{chr(97+index)}"
        if domain == "software" and seed == 61:
            sentence = (f"For {label} at the {r['site']} site of {r['primary']}'s {r['secondary']} environment, "
                        "what timeout in milliseconds and maximum number of attempts should relay use? "
                        "Apply service overrides and the site's mandatory ceiling.")
        elif domain == "software":
            sentence = (f"Request {label} runs relay on platform {r['primary']} in environment {r['secondary']} "
                        f"at site {r['site']}. Determine its effective timeout and total allowed attempts "
                        "after inheritance and the hard ceiling.")
        elif domain == "policy" and seed == 61:
            sentence = (f"For {label}, a student earning {r['income']} credits a year has lived here for {r['months']} months. "
                        f"Under {r['primary']}'s {r['secondary']} track in {r['site']}, is Training support available, "
                        "and how many credits should be granted?")
        elif domain == "policy":
            sentence = (f"Determine eligibility and the grant for {label} under the {r['secondary']} track of "
                        f"{r['primary']} in {r['site']}, for Training support: the applicant is a student, "
                        f"annual income is {r['income']} credits, and residence is {r['months']} months.")
        elif seed == 61:
            sentence = (f"For {label}, quote {r['quantity']} units of Orbit from {r['primary']} through the "
                        f"{r['secondary']} channel in {r['site']}, using {r['connector']}. Is the order compatible, "
                        "and what is its total charge including whole packs and handling?")
        else:
            sentence = (f"Request {label} needs Orbit in {r['site']} with {r['connector']}: use {r['primary']}'s "
                        f"{r['secondary']} channel for {r['quantity']} units. Report availability and the total "
                        "whole-pack charge, including the one-time handling amount.")
        sentences.append(sentence)
    if domain == "software":
        fields = ("effective_timeout_ms", "max_attempts")
        rule = "Use decimal integer strings. Maximum attempts count the first try plus all permitted retries."
    elif domain == "policy":
        fields = ("eligibility", "granted_credits")
        rule = "Use eligible or ineligible for eligibility. Use an integer credit amount for granted_credits, and 0 when ineligible."
    else:
        fields = ("availability", "total_price")
        rule = "Use available or unavailable for availability. Use integer credits for total_price, or none when unavailable."
    keys = [f'"request-{chr(97+i)}.{field}"' for i in range(len(targets)) for field in fields]
    return "\n".join(sentences) + "\n" + rule + " Return exactly these answer keys: " + ", ".join(keys) + "."


def _texts(domain, r, state, target_key):
    changed = r["key"] == target_key
    if domain == "software":
        ceiling = r["ceiling"] + (7 if changed and state == "parent_changed" else 0)
        local_timeout = r["ceiling"] - 9 if changed and state == "leaf_changed" else r["local_timeout"]
        timeout_text = (f"Local timeout override: {local_timeout} ms." if local_timeout is not None
                        else "No local timeout override; use the inherited timeout before applying the ceiling.")
        return (
            f"Configuration for platform {r['primary']}. Settings pass to nested sections. A local service assignment overrides an inherited setting, but never removes a site's hard timeout ceiling.",
            f"Environment {r['secondary']}. Inherited request timeout: {r['inherited_timeout']} ms. Default retry allowance: {r['inherited_retries']} retries.",
            f"Site {r['site']}. Hard timeout ceiling: {ceiling} ms.",
            "Service relay. Its effective timeout is the lesser of its inherited-or-overridden timeout and the site ceiling. Maximum attempts include the first try and all permitted retries.",
            timeout_text + f" Local retry override: {r['local_retries']} retries.")
    if domain == "policy":
        minimum = r["months"] + 3 if changed and state == "parent_changed" else r["minimum"]
        amount = r["scheduled"] + (11 if changed and state == "leaf_changed" else 0)
        waiver = ("Student applicants may disregard only the income ceiling; the residence minimum still applies."
                  if r["waiver"] else "No category is exempt from the income ceiling.")
        return (
            f"Community award programme {r['primary']}. A partial waiver removes only its named condition; all other eligibility conditions remain in force. Rejected applicants receive zero credits.",
            f"Award track {r['secondary']}. Eligibility requires both income within the area's ceiling and residence meeting its minimum. An eligible award is the lesser of the scheduled amount and the area's award cap.",
            f"Area {r['site']}. Annual income ceiling: {r['income_ceiling']} credits. Residence minimum: {minimum} months. {waiver} Award cap: {r['award_cap']} credits.",
            "Benefit Training support.", f"Scheduled award: {amount} credits.")
    connector = "Optical" if changed and state == "parent_changed" else r["connector"]
    price = r["pack_price"] + (7 if changed and state == "leaf_changed" else 0)
    return (
        f"Service catalogue {r['primary']}. A quote is valid only if the requested connector matches the market's supported connector.",
        f"Billing channel {r['secondary']}. Orders are sold as whole packs; a partly used pack is charged in full. Handling is charged once per order, not once per pack.",
        f"Market {r['site']}. Supported connector: {connector}.",
        "Offer Orbit.",
        f"Pack size: {r['pack_size']} units. Pack price: {price} credits. One-time handling: {r['handling']} credits per order.")


def _preorder(nodes):
    """Stable document traversal independent of targets, values and outcomes."""
    children = {}
    for node in nodes:
        children.setdefault(node["parent"], []).append(node)
    for entries in children.values():
        entries.sort(key=lambda node: node["id"])
    output = []
    def visit(node):
        output.append(node)
        for child in children.get(node["id"], []):
            visit(child)
    for root in sorted(children[None], key=lambda node: (node["source"], node["id"])):
        visit(root)
    if len(output) != len(nodes):
        raise ValueError("Unreachable public hierarchy")
    return output


def _snapshot(domain, seed, layout, structure, state, records, targets):
    nodes, shared = [], {}
    cross = structure == "cross_source"
    external_source = _source(domain, seed, "referenced-settings")
    external_root = _identifier(domain, seed, "node", "reference-root")
    if cross:
        nodes.append(_node(domain, seed, "reference-root", None, external_source,
                           "Referenced settings register. Each entry applies only to the record that explicitly imports it; adjacent entries do not share scope."))
    for r in records:
        root_key = "root|" + r["primary"]
        middle_key = "middle|" + r["primary"] + "|" + r["secondary"]
        parent_key = "parent|" + r["key"]
        root_id = _identifier(domain, seed, "node", root_key)
        middle_id = _identifier(domain, seed, "node", middle_key)
        parent_id = _identifier(domain, seed, "node", parent_key)
        source = _source(domain, seed, r["primary"])
        root, middle, parent, leaf, value = _texts(domain, r, state, targets[0]["key"])
        if layout == "concentrated":
            leaf = "\n".join((root, middle, parent, leaf))
            root = "Contents for the following entries. Each entry states its complete operative scope."
            middle = "Section heading. Its entries contain the complete applicable conditions."
            parent = "Subsection heading. Complete rules are written in the entries below."
        for key, parent_node, text in ((root_key, None, root), (middle_key, root_id, middle),
                                       (parent_key, middle_id, parent)):
            nid = _identifier(domain, seed, "node", key)
            if nid not in shared:
                node = _node(domain, seed, key, parent_node, source, text)
                shared[nid] = node
                nodes.append(node)
            elif shared[nid]["text"] != text:
                raise ValueError("Shared section contains inconsistent public rules")
        refs = []
        if cross:
            reference_key = "value|" + r["key"]
            reference_id = _identifier(domain, seed, "node", reference_key)
            leaf += f"\nOperational value reference: {external_source}#{reference_id}. Import that entry for this record only."
            refs = [reference_id]
            nodes.append(_node(domain, seed, reference_key, external_root, external_source, value))
        else:
            leaf += "\n" + value
        nodes.append(_node(domain, seed, "leaf|" + r["key"], parent_id, source, leaf, refs))
        days = 19 if state == "unrelated_changed" and r["key"] == targets[0]["key"] else 17
        administrative = {
            "software": f"Change log retention is {days} days. This is an administrative interval, not a runtime setting.",
            "policy": f"Applications are archived for {days} days after review. This archive period does not alter eligibility or the award.",
            "catalog": f"The descriptive catalogue is reviewed every {days} days. This is a maintenance schedule, not a price or compatibility rule.",
        }
        nodes.append(_node(domain, seed, "note|" + r["key"], parent_id, source, administrative[domain]))
    return {"question": _question(domain, seed, targets), "nodes": _preorder(nodes)}


PATTERNS = {
    "primary_software": r"Configuration for platform (\w+)\.",
    "secondary_software": r"Environment (\w+)\.",
    "site_software": r"Site (\w+)\.",
    "terminal_software": r"Service (relay)\.",
    "default_timeout": r"Inherited request timeout: (\d+) ms",
    "default_retries": r"Default retry allowance: (\d+) retries",
    "ceiling": r"Hard timeout ceiling: (\d+) ms",
    "local_timeout": r"Local timeout override: (\d+) ms",
    "local_retries": r"Local retry override: (\d+) retries",
    "primary_policy": r"Community award programme (\w+)\.",
    "secondary_policy": r"Award track (\w+)\.",
    "site_policy": r"Area (\w+)\.",
    "terminal_policy": r"Benefit (Training support)\.",
    "income_ceiling": r"Annual income ceiling: (\d+) credits",
    "minimum": r"Residence minimum: (\d+) months",
    "award_cap": r"Award cap: (\d+) credits",
    "scheduled": r"Scheduled award: (\d+) credits",
    "primary_catalog": r"Service catalogue (\w+)\.",
    "secondary_catalog": r"Billing channel (\w+)\.",
    "site_catalog": r"Market (\w+)\.",
    "terminal_catalog": r"Offer (Orbit)\.",
    "connector": r"Supported connector: ([\w-]+)\.",
    "pack_size": r"Pack size: (\d+) units",
    "pack_price": r"Pack price: (\d+) credits",
    "handling": r"One-time handling: (\d+) credits",
}


def _fields(text):
    result = {}
    for key, pattern in PATTERNS.items():
        values = re.findall(pattern, text)
        if len(set(values)) > 1:
            raise ValueError("Ambiguous public field: " + key)
        if values:
            result[key] = values[0]
    if "Student applicants may disregard only the income ceiling" in text:
        result["income_waiver"] = "student"
    elif "No category is exempt from the income ceiling" in text:
        result["income_waiver"] = "none"
    return result


def _requests(question, domain):
    patterns = {
        "software": (
            (r"For (request-[a-z]) at the (\w+) site of (\w+)'s (\w+) environment, what timeout in milliseconds and maximum number of attempts should (relay) use\?",
             ("label", "site", "primary", "secondary", "terminal")),
            (r"Request (request-[a-z]) runs (relay) on platform (\w+) in environment (\w+) at site (\w+)\.",
             ("label", "terminal", "primary", "secondary", "site"))),
        "policy": (
            (r"For (request-[a-z]), a (student) earning (\d+) credits a year has lived here for (\d+) months\. Under (\w+)'s (\w+) track in (\w+), is (Training support) available",
             ("label", "category", "income", "months", "primary", "secondary", "site", "terminal")),
            (r"Determine eligibility and the grant for (request-[a-z]) under the (\w+) track of (\w+) in (\w+), for (Training support): the applicant is a (student), annual income is (\d+) credits, and residence is (\d+) months\.",
             ("label", "secondary", "primary", "site", "terminal", "category", "income", "months"))),
        "catalog": (
            (r"For (request-[a-z]), quote (\d+) units of (Orbit) from (\w+) through the (\w+) channel in (\w+), using ([\w-]+)\.",
             ("label", "quantity", "terminal", "primary", "secondary", "site", "requested_connector")),
            (r"Request (request-[a-z]) needs (Orbit) in (\w+) with ([\w-]+): use (\w+)'s (\w+) channel for (\d+) units\.",
             ("label", "terminal", "site", "requested_connector", "primary", "secondary", "quantity"))),
    }
    found = []
    for pattern, keys in patterns[domain]:
        found.extend(dict(zip(keys, values)) for values in re.findall(pattern, question))
    if not found or len({item["label"] for item in found}) != len(found):
        raise ValueError("Public question does not contain unambiguous requests")
    return found


def _validate(public):
    if set(public) != {"question", "nodes"} or not isinstance(public["question"], str):
        raise ValueError("Unexpected public schema")
    nodes = public["nodes"]
    by_id = {node["id"]: node for node in nodes}
    if len(nodes) != len(by_id):
        raise ValueError("Repeated public node ID")
    visited = set()
    for node in nodes:
        if set(node) != {"id", "parent", "source", "text", "refs"}:
            raise ValueError("Unexpected public node fields")
        parent = node["parent"]
        if parent is not None:
            if parent not in visited or by_id[parent]["source"] != node["source"]:
                raise ValueError("Document preorder or source hierarchy is invalid")
        for ref in node["refs"]:
            if ref not in by_id or f"{by_id[ref]['source']}#{ref}" not in node["text"]:
                raise ValueError("Reference has no explicit public document link")
        visited.add(node["id"])
    return by_id


def evaluate_public(public: dict, domain: str, structure: str | None = None) -> dict:
    """Evaluation-only controlled-language interpretation, with no gold input."""
    if domain not in DOMAINS:
        raise ValueError("Unknown evaluation domain")
    nodes = _validate(public)
    records = []
    terminal_key = "terminal_" + domain
    for node in public["nodes"]:
        if terminal_key not in _fields(node["text"]):
            continue
        chain, cursor = [], node
        while cursor is not None:
            chain.append(cursor)
            cursor = nodes.get(cursor["parent"])
        values, origins = {}, {}
        for part in reversed(chain):
            for key, value in _fields(part["text"]).items():
                values[key], origins[key] = value, part["id"]
        for ref in node["refs"]:
            for key, value in _fields(nodes[ref]["text"]).items():
                values[key], origins[key] = value, ref
        records.append((node, values, origins))
    answers, required = {}, set()
    for query in _requests(public["question"], domain):
        scope = ("primary", "secondary", "site", "terminal")
        matches = [record for record in records
                   if all(record[1].get(key+"_"+domain) == query[key] for key in scope)]
        if len(matches) != 1:
            raise ValueError("Public request does not identify one operative record")
        node, values, origins = matches[0]
        needed = {key+"_"+domain for key in scope}
        label = query["label"]
        if domain == "software":
            timeout_key = "local_timeout" if "local_timeout" in values else "default_timeout"
            retry_key = "local_retries" if "local_retries" in values else "default_retries"
            needed.update((timeout_key, retry_key, "ceiling"))
            answers[label+".effective_timeout_ms"] = str(min(int(values[timeout_key]), int(values["ceiling"])))
            answers[label+".max_attempts"] = str(int(values[retry_key])+1)
        elif domain == "policy":
            needed.update(("income_waiver", "minimum"))
            waived = values["income_waiver"] == query["category"]
            if not waived:
                needed.add("income_ceiling")
            income_ok = waived or int(query["income"]) <= int(values["income_ceiling"])
            eligible = income_ok and int(query["months"]) >= int(values["minimum"])
            answers[label+".eligibility"] = "eligible" if eligible else "ineligible"
            if eligible:
                needed.update(("scheduled", "award_cap"))
            answers[label+".granted_credits"] = str(min(int(values["scheduled"]), int(values["award_cap"]))) if eligible else "0"
        else:
            needed.add("connector")
            available = values["connector"] == query["requested_connector"]
            answers[label+".availability"] = "available" if available else "unavailable"
            if available:
                needed.update(("pack_size", "pack_price", "handling"))
                pack_size, quantity = int(values["pack_size"]), int(query["quantity"])
                packs = (quantity + pack_size - 1)//pack_size
                answers[label+".total_price"] = str(packs*int(values["pack_price"])+int(values["handling"]))
            else:
                answers[label+".total_price"] = "none"
        required.update(origins[key] for key in needed)
        if any(origins[key] in node["refs"] for key in needed):
            required.add(node["id"])
    return {"answers": answers, "required_ids": sorted(required)}


def make_case(domain: str, seed: int, layout: str, structure: str) -> dict:
    if domain not in DOMAINS or seed not in SEEDS or layout not in LAYOUTS or structure not in STRUCTURES:
        raise ValueError("Case is outside the fixed held-out design")
    records = _records(domain, seed)
    targets = _targets(domain, seed, structure, records)
    snapshots = {state: _snapshot(domain, seed, layout, structure, state, records, targets) for state in STATES}
    evaluator = {state: evaluate_public(public, domain, structure) for state, public in snapshots.items()}
    initial = evaluator["initial"]["answers"]
    if any(evaluator[state]["answers"] == initial for state in ("parent_changed", "leaf_changed")):
        raise AssertionError("A relevant update did not change the answer")
    if evaluator["unrelated_changed"]["answers"] != initial:
        raise AssertionError("Administrative update changed the answer")
    return {"id": f"scoped-heldout-{domain}-{structure}-{layout}-s{seed}",
            "domain": domain, "seed": seed, "layout": layout, "structure": structure,
            "snapshots": snapshots, "evaluator": evaluator}


def build_suite() -> list[dict]:
    return [make_case(domain, seed, layout, structure)
            for domain, seed, layout, structure in itertools.product(DOMAINS, SEEDS, LAYOUTS, STRUCTURES)]


def public_snapshot(case: dict, state: str = "initial") -> dict:
    if state not in STATES:
        raise ValueError("Unknown snapshot")
    return copy.deepcopy(case["snapshots"][state])
