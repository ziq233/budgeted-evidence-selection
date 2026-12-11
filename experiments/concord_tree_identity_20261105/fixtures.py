"""Synthetic identity-reference tasks, frozen independently of selector scores.

Three new domains cross three evidence structures and three reference modes.
All source text is generated before independently choosing queried sources.
Exact, alias and descriptive questions share byte-identical source documents,
observations, values and answers. No role-specific target/distractor wording
is used. Seeds change names, values, attribute assignments and orders, not the
underlying templates; this is a constructed development test, not a natural
benchmark or proof of generalization. This module never calls a selector.

Each source's document order is header, scope, fact A, fact B. Source listing
and observation order use separate deterministic shuffles, independent of the
reference mode and selected targets. Each public header contains one Title
line and one Aliases line, whose two aliases are separated by semicolon.
"""

from __future__ import annotations

import hashlib
import itertools
import random


SCHEMA = "identity-reference-synthetic-v1"
DOMAINS = ("queue_config", "library_rules", "venue_booking")
STRUCTURES = ("shared", "sparse", "paired")
REFERENCES = ("exact", "alias", "descriptive")
SEEDS = tuple(range(4))
BUDGET = 2400
NAMES = ("Alder", "Bracken", "Cairn", "Dunlin", "Esker", "Fjord", "Gannet",
         "Hawthorn", "Ibis", "Larch", "Moraine", "Nacre", "Osprey", "Plover",
         "Reed", "Sorrel", "Tern", "Wren", "Yew", "Zephyr")
ALIASES = ("Amber Gate", "Blue Harbor", "Copper Bridge", "Dawn Trail",
           "Echo Lane", "Fern Court", "Golden Pier", "Hollow Brook",
           "Ivory Walk", "Jade Corner", "Kite Passage", "Lilac Wharf",
           "Moon Terrace", "North Lantern", "Olive Square", "Pearl Road",
           "Quiet Cove", "Ruby Path", "Silver Step", "Teal Arch",
           "Umber Hall", "Velvet Bend", "White Meadow", "Yellow Bay")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _public_bodies(domain: str, title: str, aliases: tuple[str, str],
                   attributes: tuple[str, str], a: int, b: int) -> tuple[str, ...]:
    """Identical domain templates for every source; no queried-role argument."""
    first, second = attributes
    header = (
        f"Title: {title}\nAliases: {aliases[0]}; {aliases[1]}\n"
        "The aliases identify this same policy record. Read its applicability "
        "statement before using an operating limit. Other records have their "
        "own limits, even when part of their scope is shared."
    )
    if domain == "queue_config":
        scope = (
            f"Applicability: workload = {first}; placement = {second}. "
            "Both fields identify the service configuration. Jobs from another "
            "workload or cluster use a separate record. The following limits "
            "apply to this configuration's normal worker pool."
        )
        fact_a = (
            f"The parallel-job limit is {a}. Count jobs actively executing on "
            "workers; queued jobs do not consume these execution slots. Stop "
            "admitting new work when all slots are occupied. Releasing a "
            "finished job makes its slot available to the next queued job."
        )
        fact_b = (
            f"The retry delay is {b} seconds after a temporary upstream failure. "
            "Measure the interval from the failed attempt's completion. This "
            "delay does not change the parallel-job limit. A rejected input "
            "is returned to its submitter instead of being retried."
        )
    elif domain == "library_rules":
        scope = (
            f"Applicability: reader group = {first}; material class = {second}. "
            "Match both fields before applying this borrowing scheme. A reader "
            "using another material class follows its corresponding record. "
            "The limits below concern ordinary items currently available."
        )
        fact_a = (
            f"The simultaneous-loan limit is {a} items. Count items currently "
            "checked out under this scheme; requests awaiting collection are "
            "not active loans. Returning an item releases one place. Reference "
            "items that must stay in the library are outside this allowance."
        )
        fact_b = (
            f"A permitted renewal extends the due date by {b} days. Apply the "
            "extension to the recorded due date, rather than the request date. "
            "This clause assumes the item is eligible for renewal and has no "
            "waiting reservation; it does not alter the simultaneous-loan limit."
        )
    elif domain == "venue_booking":
        scope = (
            f"Applicability: activity = {first}; access arrangement = {second}. "
            "The combination determines which booking policy applies. An "
            "event with a different activity or access arrangement uses its "
            "own record. These limits assume the standard room layout."
        )
        fact_a = (
            f"The attendee limit is {a} people. Include organisers and helpers "
            "who remain in the room during the event. Keep the marked exit "
            "route clear even below this limit. This figure applies to the "
            "standard layout and does not authorise additional standing places."
        )
        fact_b = (
            f"The setup allowance is {b} minutes immediately before the booked "
            "start time. Organisers may arrange approved furniture during that "
            "interval. Public admission begins at the booking time. This "
            "allowance does not include clearance after the event ends."
        )
    else:
        raise ValueError("Unknown public document domain")
    return header, scope, fact_a, fact_b


def _corpus(domain: str, seed: int) -> list[dict]:
    """Generate all public source facts without selecting any query target."""
    domain_index = DOMAINS.index(domain)
    rng = random.Random(20261105900 + 100 * domain_index + seed)
    names = rng.sample(NAMES, 6)
    aliases = rng.sample(ALIASES, 12)
    suffixes = rng.sample(range(100000, 999999), 6)
    if domain == "queue_config":
        suffix = "processing service"
        attributes = list(itertools.product(
            ("image rendering", "invoice validation", "telemetry aggregation"),
            ("northern cluster", "southern cluster")))
        a_values = rng.sample(range(3, 25), 6)
        b_values = rng.sample(range(8, 91), 6)
    elif domain == "library_rules":
        suffix = "borrowing scheme"
        attributes = list(itertools.product(
            ("undergraduate students", "postgraduate researchers", "visiting scholars"),
            ("print collections", "audiovisual collections")))
        a_values = rng.sample(range(3, 16), 6)
        b_values = rng.sample(range(7, 36), 6)
    elif domain == "venue_booking":
        suffix = "booking policy"
        attributes = list(itertools.product(
            ("music rehearsals", "practical workshops", "discussion seminars"),
            ("staff-assisted entry", "self-service entry")))
        a_values = rng.sample(range(12, 73), 6)
        b_values = rng.sample(range(15, 91), 6)
    else:
        raise ValueError("Unknown corpus domain")
    rng.shuffle(attributes)
    records = []
    for i in range(6):
        title = f"{names[i]} {suffix}"
        nicknames = (aliases[2*i], aliases[2*i+1])
        path = f"corpus/record_{suffixes[i]}.txt"
        texts = [f"Source: {path}\n{part}\n" for part in _public_bodies(
            domain, title, nicknames, attributes[i], a_values[i], b_values[i])]
        full = "".join(texts)
        version = _hash(full)
        blocks = [{"id": f"{suffixes[i]}-{kind}", "source": path,
                   "version": version, "text": text}
                  for kind, text in zip(("header", "scope", "a", "b"), texts)]
        # Internal construction fields are not emitted as public selector input.
        records.append({"title": title, "aliases": nicknames,
                        "attributes": attributes[i], "a": a_values[i],
                        "b": b_values[i], "source": path, "version": version,
                        "text": full, "blocks": blocks})
    return records


def _reference(domain: str, record: dict, mode: str) -> str:
    if mode == "exact":
        return record["title"]
    if mode == "alias":
        return f'the record with public alias "{record["aliases"][0]}"'
    if mode == "descriptive":
        first, second = record["attributes"]
        if domain == "queue_config":
            return f"the service for {first} in the {second}"
        if domain == "library_rules":
            return f"the scheme for {first} using {second}"
        if domain == "venue_booking":
            return f"the policy for {first} with {second}"
    raise ValueError("Unknown reference mode")


def make_case(domain: str, structure: str, reference: str, seed: int) -> dict:
    if (domain not in DOMAINS or structure not in STRUCTURES
            or reference not in REFERENCES or seed not in SEEDS):
        raise ValueError("Case lies outside the frozen factorial design")
    records = _corpus(domain, seed)
    domain_index = DOMAINS.index(domain)
    # Independent stream; corpus text is already complete at this point.
    target_indices = random.Random(20261106400 + 100*domain_index + seed).sample(range(6), 2)
    first = records[target_indices[0]]
    second = records[target_indices[1]] if structure == "paired" else first
    ref_a = _reference(domain, first, reference)
    ref_b = _reference(domain, second, reference)
    if domain == "queue_config":
        ask_a, ask_b = "the parallel-job limit", "the retry delay in seconds"
        key_a, key_b = "parallel_jobs", "retry_seconds"
    elif domain == "library_rules":
        ask_a, ask_b = "the simultaneous-loan limit in items", "the renewal extension in days"
        key_a, key_b = "loan_items", "renewal_days"
    else:
        ask_a, ask_b = "the attendee limit", "the setup allowance in minutes"
        key_a, key_b = "attendees", "setup_minutes"
    if structure == "sparse":
        question = f"For {ref_a}, give {ask_a}. Return exactly: {key_a}=<number>."
        answer = f"{key_a}={first['a']}"
        facts = [(first, "a")]
        used = [first]
    elif structure == "shared":
        question = (f"For {ref_a}, give {ask_a} and {ask_b}. Return exactly: "
                    f"{key_a}=<number>; {key_b}=<number>.")
        answer = f"{key_a}={first['a']}; {key_b}={first['b']}"
        facts = [(first, "a"), (first, "b")]
        used = [first]
    else:
        question = (f"Give {ask_a} for {ref_a}, and {ask_b} for {ref_b}. "
                    f"Return exactly: {key_a}=<number>; {key_b}=<number>.")
        answer = f"{key_a}={first['a']}; {key_b}={second['b']}"
        facts = [(first, "a"), (second, "b")]
        used = [first, second]
    def block_id(record, kind):
        return next(b["id"] for b in record["blocks"] if b["id"].endswith("-"+kind))
    fact_ids = sorted(block_id(record, kind) for record, kind in facts)
    decision_ids = sorted(block_id(record, "scope") for record in used) if reference == "descriptive" else []
    identity_sources = sorted(record["source"] for record in used) if reference != "descriptive" else []
    header_ids = [block_id(record, "header") for record in used] if identity_sources else []
    blocks = [block for record in records for block in record["blocks"]]
    sources = [{k: record[k] for k in ("source", "version", "text")} for record in records]
    random.Random(20261106800 + 100*domain_index + seed).shuffle(blocks)
    random.Random(20261107200 + 100*domain_index + seed).shuffle(sources)
    attribute_keys = {
        "queue_config": ("workload", "placement"),
        "library_rules": ("reader group", "material class"),
        "venue_booking": ("activity", "access arrangement"),
    }[domain]
    return {
        "id": f"identity-{domain}-{structure}-{reference}-s{seed:02d}",
        "schema": SCHEMA, "seed": seed, "budget": BUDGET,
        "factors": {"domain": domain, "structure": structure, "reference": reference},
        "question": question, "blocks": blocks, "sources": sources,
        "evaluator": {
            "fact_ids": fact_ids, "decision_ids": decision_ids,
            "identity_sources": identity_sources,
            "query_target_sources": [record["source"] for record in used],
            "descriptor_constraints": [
                {"source": record["source"],
                 "attributes": dict(zip(attribute_keys, record["attributes"]))}
                for record in used
            ] if reference == "descriptive" else [],
            "required_ids": sorted(fact_ids + decision_ids + header_ids),
            "answer": answer,
            "coverage_note": (
                "Exact/alias references require the public source identity "
                "mapping, supplied by retained headers or common navigation. "
                "Descriptive references require the applicability decision "
                "blocks; identity-only navigation cannot substitute for them. "
                "Coverage is a support diagnostic, not model answer accuracy."
            ),
        },
    }


def build_cases() -> list[dict]:
    """All 108 cells; no filtering by selector, model, budget fit or outcome."""
    return [make_case(domain, structure, reference, seed)
            for domain, structure, reference, seed in itertools.product(
                DOMAINS, STRUCTURES, REFERENCES, SEEDS)]


def fixed_live_case_ids() -> list[str]:
    """All 27 domain/structure/reference cells at seed zero, before outcomes."""
    return [make_case(domain, structure, reference, 0)["id"]
            for domain, structure, reference in itertools.product(
                DOMAINS, STRUCTURES, REFERENCES)]
