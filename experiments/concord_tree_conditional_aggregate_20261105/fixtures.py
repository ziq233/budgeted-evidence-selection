"""Three independent source conditions followed by one numeric aggregate.

Frozen design: three new synthetic themes x named/descriptive references x
seeds 10/11. Both reference styles share exactly the same corpus, source
selection, loads and answer. All twelve base cases are scheduled, with no
selector or model screening. Source text and size are established before
query targets are chosen with an independent random stream.

The three observations deliberately exercise below, exactly-at and above
the respective source threshold; their order rotates by domain and seed.
Threshold spacing exceeds the offsets, so the three loads are distinct.
This is declared stimulus construction, not a distribution of natural tasks.
The records are fictional: maintenance figures are not equipment guidance,
expense units are not actual reimbursement rules, and support allocations
are not service commitments. No selector, model or prior results are read.
"""

from __future__ import annotations

import hashlib
import itertools
import random


SCHEMA = "conditional-aggregate-synthetic-v1"
DOMAINS = ("equipment_maintenance", "expense_allowance", "support_triage")
REFERENCES = ("named", "descriptive")
SEEDS = (10, 11)
BUDGET = 2400
NAMES = ("Beacon", "Brookfield", "Crosswind", "Dewpoint", "Evergreen", "Foxglove",
         "Greenstone", "Hillcrest", "Lakeside", "Northfield", "Oakridge", "Rivermark",
         "Seabrook", "Westhaven", "Windward", "Woodside", "Baycrest", "Clearwater")
ALIASES = ("Copper Field", "Azure Trail", "Coral Walk", "Silver Gate", "Golden Cove",
           "Pearl Garden", "Emerald Pier", "Crimson Lane", "Ivory Bridge", "Teal Court",
           "Lilac Passage", "Indigo Wharf", "Amber Terrace", "Olive Corner", "Sable Arch",
           "Ruby Crossing", "Cobalt Brook", "Scarlet Porch", "Jade Harbour", "Umber Step",
           "Ochre Meadow", "Violet Canal", "Cerulean Road", "Magenta Square")


SPECS = {
    "equipment_maintenance": {
        "title_suffix": "maintenance schedule",
        "attribute_keys": ("equipment class", "operating shift"),
        "attributes": (("packaging conveyors", "ventilation fans", "circulation pumps"),
                       ("day shift", "night shift")),
        "thresholds": tuple(range(60, 301, 30)), "offset_max": 8,
        "low_mode": "routine", "high_mode": "extended", "unit": "maintenance minutes",
    },
    "expense_allowance": {
        "title_suffix": "expense allowance record",
        "attribute_keys": ("staff group", "visit category"),
        "attributes": (("field survey staff", "training facilitators", "regional auditors"),
                       ("domestic visits", "overseas visits")),
        "thresholds": tuple(range(6, 43, 4)), "offset_max": 2,
        "low_mode": "basic", "high_mode": "extended", "unit": "allowance units",
    },
    "support_triage": {
        "title_suffix": "support allocation rule",
        "attribute_keys": ("contact channel", "account group"),
        "attributes": (("email requests", "live-chat requests", "telephone requests"),
                       ("education accounts", "commercial accounts")),
        "thresholds": tuple(range(20, 111, 10)), "offset_max": 3,
        "low_mode": "regular", "high_mode": "surge", "unit": "review slots",
    },
}


NOTES = (
    "Record ownership: the named coordinator approves a revision before it becomes current. The operator logs when it was installed. A proposal awaiting approval remains separate from the active operating record.",
    "Handover notes identify unresolved work and the colleague accepting responsibility. Include the record identifier so a later reviewer can trace the handover. A handover does not itself alter an allocation value.",
    "Evidence retention keeps the original observation alongside any later correction. The correction names its author and reason. Do not replace the original entry without preserving the link between the two records.",
    "Exception handling requires a separately authorised decision. Until that decision is recorded, use the published rule. An informal comment in a conversation is not a replacement for an approved exception record.",
    "Audit entries distinguish the person recording an observation from the person reviewing it. Both roles remain visible in the history. A completed review confirms what was checked; it does not create another allocation.",
    "Archiving preserves the previous revision under its original identifier. New work uses the current revision, while a review of past work uses the revision effective at that time. Keep the effective dates with both records.",
    "Cross-record references identify related procedures without merging their limits. A shared coordinator or location does not make two records interchangeable. Review the applicability statement before transferring a value.",
    "An unresolved discrepancy is documented with the observation and relevant record identifier. The next reviewer receives that evidence. Correcting a transcription error must not silently change the separately approved rule.",
)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _bodies(domain: str, record: dict) -> tuple[str, ...]:
    """Same domain wording for all six sources, independent of query role."""
    spec = SPECS[domain]
    header = (
        f"Title: {record['title']}\nAliases: {'; '.join(record['aliases'])}\n"
        "Either alias refers to this same record. Its applicability and "
        "allocation clauses must be read together. Similar records may have "
        "different thresholds and amounts; their values are not interchangeable."
    )
    ka, kb = spec["attribute_keys"]
    va, vb = record["attributes"]
    first = f"Applicability: {ka} = {va}; {kb} = {vb}. "
    threshold, low, high, interval = record["threshold"], record["low"], record["high"], record["interval"]
    if domain == "equipment_maintenance":
        scope = (first + f"Recorded runtime of at least {threshold} operating "
                 "cycles calls for extended service; a lower runtime calls "
                 "for routine service. Compare the observation with this "
                 "schedule's own threshold.")
        a = (f"The routine service allocation is {low} maintenance minutes. "
             f"The extended service allocation is {high} maintenance minutes. "
             "These are separate alternatives for one observation; do not "
             "add both allocations for the same equipment record.")
        b = (f"The completed service entry is reviewed within {interval} hours. "
             "This administrative interval begins after the work is recorded. "
             "It is separate from the allocated maintenance minutes and does "
             "not affect the runtime threshold used to select a service class.")
    elif domain == "expense_allowance":
        scope = (first + f"A visit lasting {threshold} days or longer belongs "
                 "to the extended allowance band. Shorter visits belong to "
                 "the basic band. Use this record's duration boundary even "
                 "when another staff group has a different one.")
        a = (f"The basic band grants {low} allowance units; the extended band "
             f"grants {high} allowance units. Units are fictional accounting "
             "quantities for this dataset, not a currency or an actual payout. "
             "Select one band per visit before combining several records.")
        b = (f"The supporting visit record is checked within {interval} days "
             "after submission. This review interval is not part of the "
             "visit duration and is not added to the allowance. A correction "
             "to supporting paperwork remains attached to its original visit.")
    else:
        scope = (first + f"When the observed queue reaches {threshold} open "
                 "cases, activate surge allocation. A queue below that count "
                 "uses regular allocation. Evaluate each account-channel "
                 "record separately using its own queue count and threshold.")
        a = (f"Regular allocation provides {low} review slots, whereas surge "
             f"allocation provides {high} review slots. A slot is one planned "
             "case review in the next work window. These figures describe "
             "alternative allocations; they are not cumulative for one queue.")
        b = (f"The next queue status update is recorded within {interval} "
             "minutes. The update interval does not change the number of "
             "review slots. Preserve the observation time with its queue "
             "count so a later update is not mistaken for the earlier state.")
    return header, scope, a, b


def _corpus(domain: str, seed: int) -> list[dict]:
    index = DOMAINS.index(domain)
    rng = random.Random(20261114000 + index*100 + seed)
    spec = SPECS[domain]
    names = rng.sample(NAMES, 6)
    aliases = rng.sample(ALIASES, 12)
    suffixes = rng.sample(range(100000, 999999), 6)
    attributes = list(itertools.product(*spec["attributes"]))
    rng.shuffle(attributes)
    sizes = [4, 4, 8, 8, 12, 12]
    rng.shuffle(sizes)
    thresholds = rng.sample(spec["thresholds"], 6)
    low_values = rng.sample(range(12, 55), 6)
    intervals = rng.sample(range(2, 21), 6)
    records = []
    for i in range(6):
        record = {
            "title": f"{names[i]} {spec['title_suffix']}",
            "aliases": (aliases[2*i], aliases[2*i+1]),
            "attributes": attributes[i], "source": f"corpus/record_{suffixes[i]}.txt",
            "threshold": thresholds[i], "low": low_values[i],
            "high": low_values[i]+rng.randrange(11, 37), "interval": intervals[i],
            "block_count": sizes[i],
        }
        bodies = list(_bodies(domain, record))+list(NOTES[:sizes[i]-4])
        kinds = ["header", "scope", "a", "b"] + [f"note{n+1}" for n in range(sizes[i]-4)]
        texts = [f"Source: {record['source']}\n{body}\n" for body in bodies]
        full = "".join(texts)
        version = _hash(full)
        record.update({"text": full, "version": version,
            "blocks": [{"id": f"{suffixes[i]}-{kind}", "source": record["source"],
                        "version": version, "text": text}
                       for kind, text in zip(kinds, texts)]})
        records.append(record)
    return records


def _description(domain: str, record: dict) -> str:
    first, second = record["attributes"]
    if domain == "equipment_maintenance":
        return f"the schedule for {first} on the {second}"
    if domain == "expense_allowance":
        return f"the allowance record for {first} making {second}"
    return f"the rule for {first} from {second}"


def _observation(domain: str, load: int) -> str:
    if domain == "equipment_maintenance":
        return f"recorded runtime is {load} operating cycles"
    if domain == "expense_allowance":
        return f"the visit lasts {load} days"
    return f"the observed queue contains {load} open cases"


def make_case(domain: str, reference: str, seed: int) -> dict:
    if domain not in DOMAINS or reference not in REFERENCES or seed not in SEEDS:
        raise ValueError("Case is outside the frozen design")
    records = _corpus(domain, seed)
    index = DOMAINS.index(domain)
    spec = SPECS[domain]
    qrng = random.Random(20261115000 + index*100 + seed)
    targets = qrng.sample(records, 3)
    # Three prescribed threshold relations, rotated without observing outputs.
    relations = [-1, 0, 1]
    rotation = (index+seed) % 3
    relations = relations[rotation:]+relations[:rotation]
    loads = [r["threshold"]+sign*qrng.randrange(1, spec["offset_max"]+1)
             for r, sign in zip(targets, relations)]
    if len(set(loads)) != 3 or min(loads) < 0:
        raise AssertionError("Threshold spacing contract broken")
    lines, conditions = [], []
    for position, (record, load, relation) in enumerate(zip(targets, loads, relations), 1):
        if reference == "descriptive":
            ref = _description(domain, record)
        elif position == 2:
            ref = f'the record with public alias "{record["aliases"][0]}"'
        else:
            ref = record["title"]
        lines.append(f"{position}. For {ref}, {_observation(domain, load)}.")
        is_high = load >= record["threshold"]
        conditions.append({
            "source": record["source"], "observed_load": load,
            "public_threshold": record["threshold"], "comparison": ">=",
            "relation": {-1:"below", 0:"equal", 1:"above"}[relation],
            "selected_mode": spec["high_mode"] if is_high else spec["low_mode"],
            "selected_value": record["high"] if is_high else record["low"],
            "low_mode": spec["low_mode"], "high_mode": spec["high_mode"],
            "low_value": record["low"], "high_value": record["high"],
            "allocation_unit": spec["unit"],
        })
    question = (
        "Evaluate the following three observations independently:\n" + "\n".join(lines)
        + f"\nUse each record's own condition to select its applicable allocation "
          f"in {spec['unit']}, then add the three selected allocations. Do not "
          "combine queue counts or durations before applying the conditions. "
          "Return exactly: total_allocation=<number>."
    )
    def bid(record, kind):
        return next(b["id"] for b in record["blocks"] if b["id"].endswith("-"+kind))
    fact_ids = sorted(bid(r, "a") for r in targets)
    decision_ids = sorted(bid(r, "scope") for r in targets)
    identities = sorted(r["source"] for r in targets) if reference == "named" else []
    headers = [bid(r, "header") for r in targets] if identities else []
    constraints = [{"source": r["source"],
                    "attributes": dict(zip(spec["attribute_keys"], r["attributes"]))}
                   for r in targets] if reference == "descriptive" else []
    blocks = [b for r in records for b in r["blocks"]]
    sources = [{k:r[k] for k in ("source", "version", "text")} for r in records]
    random.Random(20261116000 + index*100 + seed).shuffle(blocks)
    random.Random(20261117000 + index*100 + seed).shuffle(sources)
    return {
        "id": f"conditional-aggregate-{domain}-{reference}-s{seed:02d}",
        "schema": SCHEMA, "seed": seed, "budget": BUDGET,
        "factors": {"domain": domain, "reference": reference,
                    "task_type": "conditional_aggregate"},
        "question": question, "blocks": blocks, "sources": sources,
        "evaluator": {
            "fact_ids": fact_ids, "decision_ids": decision_ids,
            "identity_sources": identities,
            "required_ids": sorted(fact_ids+decision_ids+headers),
            "answer": f"total_allocation={sum(c['selected_value'] for c in conditions)}",
            "query_target_sources": [r["source"] for r in targets],
            "descriptor_constraints": constraints, "conditions": conditions,
            "source_block_counts": {r["source"]:r["block_count"] for r in records},
            "coverage_note": (
                "All three numeric allocation clauses AND all three source "
                "condition clauses are needed. Named references additionally "
                "need the public identity/alias mapping; navigation may supply "
                "identity but may not replace applicability or threshold text. "
                "Evidence coverage is not measured model accuracy."
            ),
        },
    }


def build_cases() -> list[dict]:
    """All 12 base cases, never filtered by score, coverage or model outcome."""
    return [make_case(domain, reference, seed)
            for domain, reference, seed in itertools.product(DOMAINS, REFERENCES, SEEDS)]


def fixed_live_case_ids() -> list[str]:
    """All twelve cases; both reference styles and both new seeds."""
    return [case["id"] for case in build_cases()]
