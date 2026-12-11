"""Independent, sealed branch-binding fixtures; no selector dependency.

Four different public semantics are used: resource packing, priority decisions,
progressive billing, and dependency scheduling with a maintenance exclusion.
The two layouts preserve the same facts and questions.  Reference certificates
are sufficient public evidence sets, not claims of minimal necessity.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import random
import re


DOMAINS = ("software", "policy", "catalog", "workflow")
SEEDS = (71, 72)
LAYOUTS = ("concentrated", "ancestor_separated")
STRUCTURES = ("local_sparse", "local_dense", "cross_source")
STATES = ("initial", "parent_changed", "leaf_changed", "unrelated_changed")


def _id(domain, seed, kind, key):
    value = hashlib.sha256(f"branch-unseen-v1|{domain}|{seed}|{kind}|{key}".encode()).hexdigest()[:12]
    return ("n" if kind == "node" else "d") + value


def _source(domain, seed, key):
    return "corpus/" + _id(domain, seed, "source", key) + ".txt"


def _node(domain, seed, key, parent, source, text, refs=()):
    return {"id": _id(domain, seed, "node", key), "parent": parent,
            "source": source, "text": text, "refs": list(refs)}


def _records(domain, seed):
    rng = random.Random(f"independent-branch-world|{domain}|{seed}")
    organizations = rng.sample(("Cedar", "Aster", "Wren", "Mistral", "Briar", "Tern"), 2)
    sites = rng.sample(("Eastbank", "Hilltop", "Lakeside", "Westport"), 2)
    records = []
    for a, primary in enumerate(organizations):
        for b, secondary in enumerate(("regular", "priority")):
            inherited_memory = rng.randrange(4, 9)
            queue_factor = rng.randrange(2, 5)
            for c, site in enumerate(sites):
                local_memory = inherited_memory + 2 if (a+b+c+seed) % 2 else None
                effective_memory = local_memory or inherited_memory
                reserved = rng.randrange(2, 8)
                slots = rng.randrange(3, 7)
                maintenance_start = rng.randrange(30, 61)
                record = {
                    "key": "|".join((primary, secondary, site)),
                    "primary": primary, "secondary": secondary, "site": site,
                    "default_memory": inherited_memory, "local_memory": local_memory,
                    "reserved": reserved, "installed": reserved+slots*effective_memory+1,
                    "queue_factor": queue_factor,
                    "direct_hours": rng.randrange(40, 71), "review_years": rng.randrange(2, 6),
                    "automatic_days": rng.randrange(1, 4), "review_days": rng.randrange(6, 10),
                    "included": rng.randrange(2, 6), "band": rng.randrange(3, 7),
                    "base_rate": rng.randrange(9, 16), "overage_rate": rng.randrange(3, 8),
                    "maintenance_start": maintenance_start,
                    "maintenance_end": maintenance_start+rng.randrange(7, 13),
                    "duration": rng.randrange(5, 10),
                    "finish_a": maintenance_start-4, "finish_b": maintenance_start-2,
                }
                records.append(record)
    return records


def _targets(domain, seed, structure, records):
    ordered = list(records)
    random.Random(f"independent-branch-question|{domain}|{seed}").shuffle(ordered)
    return ordered if structure == "local_dense" else ordered[:1]


def _query_values(domain, index, record):
    if domain == "policy":
        # Dense questions include automatic, review and rejected routes.  The
        # first request is the same in sparse/dense, with effective updates.
        return {"hours": record["direct_hours"]+(2 if index % 3 == 0 else -3),
                "years": record["review_years"]+(1 if index % 3 != 2 else -1)}
    if domain == "catalog":
        quantity = (record["included"]+record["band"]+2 if index % 3 == 0
                    else record["included"]-1 if index % 3 == 1
                    else record["included"]+record["band"])
        return {"quantity": quantity}
    if domain == "workflow":
        return {"release": record["maintenance_start"]-5 if index % 2 == 0
                else record["maintenance_end"]+3}
    return {}


FIELDS = {
    "software": ("worker_slots", "queue_limit"),
    "policy": ("decision", "processing_days"),
    "catalog": ("billable_units", "total_charge"),
    "workflow": ("start_minute", "finish_minute"),
}


def _question(domain, seed, targets):
    lines = []
    for i, r in enumerate(targets):
        label = f"request-{chr(97+i)}"
        q = _query_values(domain, i, r)
        if domain == "software" and seed == 71:
            text = (f"For {label}, how many extractor workers fit in the {r['site']} pool of "
                    f"{r['primary']}'s {r['secondary']} lane, and what is the resulting queue limit? "
                    "Account for reserved memory and the applicable per-worker assignment.")
        elif domain == "software":
            text = (f"Determine worker slots and queue capacity for {label}: extractor uses platform "
                    f"{r['primary']}, lane {r['secondary']}, pool {r['site']}. Count whole workers after reservations.")
        elif domain == "policy" and seed == 71:
            text = (f"For {label}, assess the Merit certificate under {r['primary']}'s {r['secondary']} route "
                    f"in {r['site']}. The applicant reports {q['hours']} volunteer hours and {q['years']} "
                    "years of membership. Which decision applies, and how many processing days follow?")
        elif domain == "policy":
            text = (f"An applicant with {q['years']} years of membership and {q['hours']} volunteer hours "
                    f"requests the Merit certificate in {r['site']} through the {r['secondary']} route "
                    f"of {r['primary']} for {label}. Give the decision and its processing time.")
        elif domain == "catalog" and seed == 71:
            text = (f"For {label}, price {q['quantity']} Nimbus units from {r['primary']}'s {r['secondary']} "
                    f"catalogue in {r['site']}. How many units are billable after the allowance, and what "
                    "is the charge under the marginal price bands?")
        elif domain == "catalog":
            text = (f"Use the {r['secondary']} catalogue of {r['primary']} for {label} in {r['site']}: "
                    f"the order contains {q['quantity']} Nimbus units. Report billable units and the total "
                    "charge, applying the included allowance before the two price bands.")
        elif seed == 71:
            text = (f"For {label}, schedule dispatch for project {r['primary']}, line {r['secondary']}, "
                    f"cell {r['site']}, no earlier than minute {q['release']}. Give its earliest start "
                    "and finish after both prerequisites, respecting maintenance.")
        else:
            text = (f"Dispatch in {r['site']} on {r['primary']}'s {r['secondary']} line is released at "
                    f"minute {q['release']} for {label}. When can it start and finish if all linked "
                    "predecessors must finish first and execution cannot cross maintenance?")
        lines.append(text)
    keys = [f'"request-{chr(97+i)}.{field}"' for i in range(len(targets)) for field in FIELDS[domain]]
    categorical = " Use automatic, review, or rejected for decision." if domain == "policy" else ""
    return ("\n".join(lines)+"\nNumeric values must be bare decimal integer strings, without units, "
            "commas, or explanations."+categorical+" Return exactly these answer keys: "+", ".join(keys)+".")


RULES = {
    "software": ("Allocate only whole workers from installed memory after subtracting the reserve; "
                 "negative remaining memory admits zero workers. A local per-worker assignment replaces "
                 "the inherited assignment."),
    "policy": ("Apply the rules in order: an active restriction rejects the application first; otherwise "
               "meeting the direct-service threshold gives automatic approval; otherwise an endorsed "
               "applicant meeting the membership threshold goes to review; all remaining applications "
               "are rejected. A restriction also vetoes an endorsed or direct-service route."),
    "catalog": ("Subtract the included allowance from ordered units, with a minimum of zero billable "
                "units. Price bands are marginal: only units beyond the first band use the overage rate."),
    "workflow": ("Start no earlier than release, line opening, and every linked predecessor's finish. "
                 "Execution is continuous and cannot overlap maintenance. If the earliest execution "
                 "would overlap it, postpone the start to maintenance end. Finishing exactly at "
                 "maintenance start, or starting exactly at maintenance end, is permitted."),
}


def _texts(domain, r, state, first):
    changed = r["key"] == first["key"]
    if domain == "software":
        memory = r["local_memory"] or r["default_memory"]
        reserve = r["reserved"]+(memory if changed and state == "parent_changed" else 0)
        local = memory*2 if changed and state == "leaf_changed" else r["local_memory"]
        value = (f"Local memory per worker: {local} GiB." if local is not None
                 else "No local memory assignment; use the inherited memory per worker.")
        return (f"Runtime platform {r['primary']}. "+RULES[domain],
                f"Execution lane {r['secondary']}. Inherited memory per worker: {r['default_memory']} GiB. "
                f"The queue limit equals admitted workers times the queue multiplier. Queue multiplier: {r['queue_factor']}.",
                f"Pool {r['site']}. Installed memory: {r['installed']} GiB. Reserved memory: {reserve} GiB.",
                "Task extractor.", value)
    if domain == "policy":
        hours = r["direct_hours"]+(5 if changed and state == "parent_changed" else 0)
        restricted = "active" if changed and state == "leaf_changed" else "clear"
        return (f"Recognition programme {r['primary']}. "+RULES[domain],
                f"Application route {r['secondary']}. Rejected applications have zero processing days. "
                "Approved applications use the automatic time; review applications use the review time.",
                f"District {r['site']}. Direct-service threshold: {hours} hours. Membership threshold: {r['review_years']} years. "
                f"Automatic processing: {r['automatic_days']} days. Review processing: {r['review_days']} days.",
                "Certificate Merit.", f"Restriction status: {restricted}. Endorsement status: endorsed.")
    if domain == "catalog":
        included = r["included"]+(2 if changed and state == "parent_changed" else 0)
        rate = r["base_rate"]+(3 if changed and state == "leaf_changed" else 0)
        return (f"Supplier {r['primary']}. "+RULES[domain],
                f"Catalogue channel {r['secondary']}. The total charge is the first-band charge plus the "
                "overage charge; there are no other fees.",
                f"Sales area {r['site']}. Included allowance: {included} units. First price band: {r['band']} billable units.",
                "Product Nimbus.", f"First-band rate: {rate} credits per unit. Overage rate: {r['overage_rate']} credits per unit.")
    end = r["maintenance_end"]+(5 if changed and state == "parent_changed" else 0)
    duration = r["duration"]+(3 if changed and state == "leaf_changed" else 0)
    return (f"Delivery project {r['primary']}. "+RULES[domain],
            f"Production line {r['secondary']}. Line opening: minute 10. The stated duration includes "
            "setup and execution; finish is start plus duration.",
            f"Work cell {r['site']}. Maintenance starts at minute {r['maintenance_start']} and ends at minute {end}.",
            "Operation dispatch.", f"Execution duration: {duration} minutes.")


def _preorder(nodes):
    children = {}
    for node in nodes:
        children.setdefault(node["parent"], []).append(node)
    for group in children.values():
        group.sort(key=lambda n: n["id"])
    output = []
    def visit(node):
        output.append(node)
        for child in children.get(node["id"], []):
            visit(child)
    for root in sorted(children[None], key=lambda n: (n["source"], n["id"])):
        visit(root)
    if len(output) != len(nodes):
        raise ValueError("Hierarchy has unreachable nodes")
    return output


def _snapshot(domain, seed, layout, structure, state, records, targets):
    nodes, seen = [], {}
    cross = structure == "cross_source"
    remote_source = _source(domain, seed, "linked-records")
    remote_root = _id(domain, seed, "node", "linked-root")
    if cross:
        nodes.append(_node(domain, seed, "linked-root", None, remote_source,
                           "Linked record register. The importing entry identifies which record applies; neighbouring records are independent."))
    for r in records:
        source = _source(domain, seed, r["primary"])
        root_key = "organization|"+r["primary"]
        middle_key = "section|"+r["primary"]+"|"+r["secondary"]
        parent_key = "area|"+r["key"]
        root_id, middle_id, parent_id = [_id(domain, seed, "node", x) for x in (root_key, middle_key, parent_key)]
        root, middle, parent, leaf, values = _texts(domain, r, state, targets[0])
        if layout == "concentrated":
            leaf = "\n".join((root, middle, parent, leaf))
            root = "Document contents. Operative rules and names are restated in each complete entry."
            middle = "Section index. Consult each complete entry for its scope and instructions."
            parent = "Entry group. The entries carry their complete applicable conditions."
        for key, pid, text in ((root_key, None, root), (middle_key, root_id, middle), (parent_key, middle_id, parent)):
            nid = _id(domain, seed, "node", key)
            if nid in seen:
                if seen[nid]["text"] != text:
                    raise ValueError("Shared public scope has inconsistent facts")
            else:
                node = _node(domain, seed, key, pid, source, text)
                seen[nid] = node
                nodes.append(node)
        refs = []
        if domain == "workflow":
            leaf += "\n"+values
            for letter in ("a", "b"):
                key = "completion|"+r["key"]+"|"+letter
                nid = _id(domain, seed, "node", key)
                dep_source = remote_source if cross else source
                # Local completions are siblings in a different document
                # branch, not ancestors of the dependent operation.
                dep_parent = remote_root if cross else root_id
                text = f"Predecessor {letter.upper()} completed at minute {r['finish_'+letter]}."
                nodes.append(_node(domain, seed, key, dep_parent, dep_source, text))
                leaf += f"\nPrerequisite {letter.upper()} completion: {dep_source}#{nid}. Wait for this linked predecessor."
                refs.append(nid)
        elif cross:
            key = "assignment|"+r["key"]
            nid = _id(domain, seed, "node", key)
            nodes.append(_node(domain, seed, key, remote_root, remote_source, values))
            leaf += f"\nAssignment record: {remote_source}#{nid}. Apply this linked record to this entry."
            refs.append(nid)
        else:
            leaf += "\n"+values
        nodes.append(_node(domain, seed, "entry|"+r["key"], parent_id, source, leaf, refs))
        interval = 29 if state == "unrelated_changed" and r["key"] == targets[0]["key"] else 27
        nodes.append(_node(domain, seed, "archive|"+r["key"], parent_id, source,
                           f"Administrative archive review interval: {interval} days. This interval does not change operative rules or assignments."))
    return {"question": _question(domain, seed, targets), "nodes": _preorder(nodes)}


PATTERNS = {
    "primary_software": r"Runtime platform (\w+)\.",
    "secondary_software": r"Execution lane (\w+)\.",
    "site_software": r"Pool (\w+)\.", "terminal_software": r"Task (extractor)\.",
    "default_memory": r"Inherited memory per worker: (\d+) GiB",
    "local_memory": r"Local memory per worker: (\d+) GiB",
    "installed": r"Installed memory: (\d+) GiB", "reserved": r"Reserved memory: (\d+) GiB",
    "queue_factor": r"Queue multiplier: (\d+)\.",
    "primary_policy": r"Recognition programme (\w+)\.",
    "secondary_policy": r"Application route (\w+)\.",
    "site_policy": r"District (\w+)\.", "terminal_policy": r"Certificate (Merit)\.",
    "direct_hours": r"Direct-service threshold: (\d+) hours",
    "review_years": r"Membership threshold: (\d+) years",
    "automatic_days": r"Automatic processing: (\d+) days", "review_days": r"Review processing: (\d+) days",
    "restriction": r"Restriction status: (active|clear)\.",
    "endorsement": r"Endorsement status: (endorsed|absent)\.",
    "primary_catalog": r"Supplier (\w+)\.", "secondary_catalog": r"Catalogue channel (\w+)\.",
    "site_catalog": r"Sales area (\w+)\.", "terminal_catalog": r"Product (Nimbus)\.",
    "included": r"Included allowance: (\d+) units", "band": r"First price band: (\d+) billable units",
    "base_rate": r"First-band rate: (\d+) credits per unit", "overage_rate": r"Overage rate: (\d+) credits per unit",
    "primary_workflow": r"Delivery project (\w+)\.", "secondary_workflow": r"Production line (\w+)\.",
    "site_workflow": r"Work cell (\w+)\.", "terminal_workflow": r"Operation (dispatch)\.",
    "opening": r"Line opening: minute (\d+)\.",
    "maintenance_start": r"Maintenance starts at minute (\d+) and ends at minute \d+\.",
    "maintenance_end": r"Maintenance starts at minute \d+ and ends at minute (\d+)\.",
    "duration": r"Execution duration: (\d+) minutes",
    "finish_a": r"Predecessor A completed at minute (\d+)\.",
    "finish_b": r"Predecessor B completed at minute (\d+)\.",
}

MIDDLE_RULES = {
    "software": "The queue limit equals admitted workers times the queue multiplier.",
    "policy": "Rejected applications have zero processing days. Approved applications use the automatic time; review applications use the review time.",
    "catalog": "The total charge is the first-band charge plus the overage charge; there are no other fees.",
    "workflow": "The stated duration includes setup and execution; finish is start plus duration.",
}


def _fields(text):
    fields = {}
    for key, pattern in PATTERNS.items():
        values = re.findall(pattern, text)
        if len(set(values)) > 1:
            raise ValueError("Ambiguous public field: "+key)
        if values:
            fields[key] = values[0]
    for domain in DOMAINS:
        if RULES[domain] in text:
            fields["rule_"+domain] = "recognized"
        if MIDDLE_RULES[domain] in text:
            fields["middle_rule_"+domain] = "recognized"
    if "No local memory assignment; use the inherited memory per worker." in text:
        fields["memory_assignment"] = "inherited"
    if "local_memory" in fields:
        if "memory_assignment" in fields:
            raise ValueError("Conflicting memory assignment declarations")
        fields["memory_assignment"] = "local"
    return fields


def _requests(question, domain):
    patterns = {
        "software": (
            (r"For (request-[a-z]), how many (extractor) workers fit in the (\w+) pool of (\w+)'s (\w+) lane",
             ("label", "terminal", "site", "primary", "secondary")),
            (r"Determine worker slots and queue capacity for (request-[a-z]): (extractor) uses platform (\w+), lane (\w+), pool (\w+)\.",
             ("label", "terminal", "primary", "secondary", "site"))),
        "policy": (
            (r"For (request-[a-z]), assess the (Merit) certificate under (\w+)'s (\w+) route in (\w+)\. The applicant reports (\d+) volunteer hours and (\d+) years of membership\.",
             ("label", "terminal", "primary", "secondary", "site", "hours", "years")),
            (r"An applicant with (\d+) years of membership and (\d+) volunteer hours requests the (Merit) certificate in (\w+) through the (\w+) route of (\w+) for (request-[a-z])\.",
             ("years", "hours", "terminal", "site", "secondary", "primary", "label"))),
        "catalog": (
            (r"For (request-[a-z]), price (\d+) (Nimbus) units from (\w+)'s (\w+) catalogue in (\w+)\.",
             ("label", "quantity", "terminal", "primary", "secondary", "site")),
            (r"Use the (\w+) catalogue of (\w+) for (request-[a-z]) in (\w+): the order contains (\d+) (Nimbus) units\.",
             ("secondary", "primary", "label", "site", "quantity", "terminal"))),
        "workflow": (
            (r"For (request-[a-z]), schedule (dispatch) for project (\w+), line (\w+), cell (\w+), no earlier than minute (\d+)\.",
             ("label", "terminal", "primary", "secondary", "site", "release")),
            (r"Dispatch in (\w+) on (\w+)'s (\w+) line is released at minute (\d+) for (request-[a-z])\.",
             ("site", "primary", "secondary", "release", "label"))),
    }
    found = []
    for pattern, keys in patterns[domain]:
        for groups in re.findall(pattern, question):
            item = dict(zip(keys, groups))
            if domain == "workflow":
                item["terminal"] = "dispatch"
            found.append(item)
    if not found or len({x["label"] for x in found}) != len(found):
        raise ValueError("Question lacks uniquely recognizable requests")
    return found


def _validate(public):
    if set(public) != {"question", "nodes"}:
        raise ValueError("Unexpected public schema")
    nodes = {n["id"]: n for n in public["nodes"]}
    if len(nodes) != len(public["nodes"]):
        raise ValueError("Duplicate public node IDs")
    seen = set()
    for n in public["nodes"]:
        if set(n) != {"id", "parent", "source", "text", "refs"}:
            raise ValueError("Unexpected node fields")
        if n["parent"] is not None:
            if n["parent"] not in seen or nodes[n["parent"]]["source"] != n["source"]:
                raise ValueError("Invalid document hierarchy or order")
        if len(n["refs"]) != len(set(n["refs"])):
            raise ValueError("Repeated reference")
        for ref in n["refs"]:
            if ref not in nodes or nodes[ref]["source"]+"#"+ref not in n["text"]:
                raise ValueError("Reference is not an explicit public link")
        seen.add(n["id"])
    return nodes


def evaluate_public(public, domain, structure=None):
    """Evaluation-only interpreter; every value comes from question/node text.

    This intentionally recognizes a controlled public language and raises on
    missing or inconsistent facts. It does not infer missing facts or consume
    generation records, case IDs, states, seeds, or existing gold labels.
    """
    if domain not in DOMAINS:
        raise ValueError("Unknown domain")
    nodes = _validate(public)
    records = []
    for node in public["nodes"]:
        if "terminal_"+domain not in _fields(node["text"]):
            continue
        chain, current = [], node
        while current is not None:
            chain.append(current)
            current = nodes.get(current["parent"])
        values, origins = {}, {}
        for part in list(reversed(chain))+[nodes[ref] for ref in node["refs"]]:
            for key, value in _fields(part["text"]).items():
                if key in values and values[key] != value:
                    raise ValueError("Conflicting facts in one operative scope: "+key)
                values[key], origins[key] = value, part["id"]
        records.append((node, values, origins))
    answers, required = {}, set()
    for query in _requests(public["question"], domain):
        scope = ("primary", "secondary", "site", "terminal")
        matched = [r for r in records if all(r[1].get(k+"_"+domain) == query[k] for k in scope)]
        if len(matched) != 1:
            raise ValueError("Request does not bind to one public branch")
        node, values, origins = matched[0]
        needed = {k+"_"+domain for k in scope} | {"rule_"+domain, "middle_rule_"+domain}
        label = query["label"]
        if domain == "software":
            memory_key = "local_memory" if values["memory_assignment"] == "local" else "default_memory"
            needed.update(("memory_assignment", memory_key, "installed", "reserved", "queue_factor"))
            memory = int(values[memory_key])
            if memory <= 0:
                raise ValueError("Per-worker memory must be positive")
            workers = max(0, int(values["installed"])-int(values["reserved"]))//memory
            answers[label+".worker_slots"] = str(workers)
            answers[label+".queue_limit"] = str(workers*int(values["queue_factor"]))
        elif domain == "policy":
            needed.update(("restriction", "direct_hours"))
            if values["restriction"] == "active":
                decision, days = "rejected", 0
            elif int(query["hours"]) >= int(values["direct_hours"]):
                needed.add("automatic_days")
                decision, days = "automatic", int(values["automatic_days"])
            else:
                needed.update(("endorsement", "review_years"))
                if values["endorsement"] == "endorsed" and int(query["years"]) >= int(values["review_years"]):
                    needed.add("review_days")
                    decision, days = "review", int(values["review_days"])
                else:
                    decision, days = "rejected", 0
            answers[label+".decision"], answers[label+".processing_days"] = decision, str(days)
        elif domain == "catalog":
            needed.update(("included", "band", "base_rate", "overage_rate"))
            units = max(0, int(query["quantity"])-int(values["included"]))
            lower = min(units, int(values["band"]))
            total = lower*int(values["base_rate"])+(units-lower)*int(values["overage_rate"])
            answers[label+".billable_units"], answers[label+".total_charge"] = str(units), str(total)
        else:
            needed.update(("opening", "finish_a", "finish_b", "maintenance_start", "maintenance_end", "duration"))
            start = max(int(query["release"]), *(int(values[k]) for k in ("opening", "finish_a", "finish_b")))
            begin, end, duration = (int(values[k]) for k in ("maintenance_start", "maintenance_end", "duration"))
            if end <= begin or duration <= 0:
                raise ValueError("Invalid maintenance interval or duration")
            if start < end and start+duration > begin:
                start = end
            answers[label+".start_minute"], answers[label+".finish_minute"] = str(start), str(start+duration)
        for key in needed:
            if key not in origins:
                raise ValueError("Missing public fact or recognized rule: "+key)
            required.add(origins[key])
        required.add(node["id"])
    suffix = public["question"].split("Return exactly these answer keys: ")
    if len(suffix) != 2 or set(re.findall(r'"([^"]+)"', suffix[1])) != set(answers):
        raise ValueError("Output keys disagree with the public question")
    return {"answers": answers, "required_ids": sorted(required)}


def make_case(domain, seed, layout, structure):
    if domain not in DOMAINS or seed not in SEEDS or layout not in LAYOUTS or structure not in STRUCTURES:
        raise ValueError("Case outside fixed independent design")
    records = _records(domain, seed)
    targets = _targets(domain, seed, structure, records)
    snapshots = {s: _snapshot(domain, seed, layout, structure, s, records, targets) for s in STATES}
    evaluator = {s: evaluate_public(public, domain, structure) for s, public in snapshots.items()}
    initial = evaluator["initial"]["answers"]
    if any(evaluator[s]["answers"] == initial for s in ("parent_changed", "leaf_changed")):
        raise AssertionError("Relevant change did not alter the public answer")
    if evaluator["unrelated_changed"]["answers"] != initial:
        raise AssertionError("Administrative change altered the public answer")
    return {"id": f"branch-unseen-{domain}-{structure}-{layout}-s{seed}", "domain": domain,
            "seed": seed, "layout": layout, "structure": structure,
            "snapshots": snapshots, "evaluator": evaluator}


def build_suite():
    return [make_case(*args) for args in itertools.product(DOMAINS, SEEDS, LAYOUTS, STRUCTURES)]


def public_snapshot(case, state="initial"):
    if state not in STATES:
        raise ValueError("Unknown snapshot")
    return copy.deepcopy(case["snapshots"][state])
