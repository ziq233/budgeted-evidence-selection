"""A fixed offline structural screen, independent of selector outcomes.

This is a mechanism benchmark, not evidence of real-world cross-domain
generality. It varies the *operation* (conditional sum, conditional maximum,
direct lookup), dependency locality (same or cross source), evidence density
(three or all six records), reference style, and descriptor placement.

Every combination is retained: 3 operations x 3 structures x 3 references x
2 descriptor layouts x 2 new seeds = 108 base cases. Corpus generation is
independent of the operation, question wording and target sampling. Within a
seed, a layout changes locations, not values, identities or target choices.

The paired descriptor layout moves one applicability field into the header
body. It does not insert that field in the title/alias navigation directory.
Cross-source cases cyclically move value clauses to another existing source;
explicit public references identify their locations. Source count and block
count remain unchanged. Dense cases require all six records and expose the
limited room for pruning. Direct lookup does not need threshold inference.

No selector, model, result file or previous evaluation is imported here.
Answer labels and required evidence identifiers exist only in ``evaluator``.
Only question, observation text and provenance may be given to selectors.
All numbers describe fictional resource allocations, not external standards.
"""

from __future__ import annotations

import hashlib
import itertools
import random


SCHEMA = "binding-structural-screen-v1"
OPERATIONS = ("sum", "maximum", "direct_low")
STRUCTURES = ("local_sparse", "cross_source_sparse", "local_dense")
REFERENCES = ("named", "alias", "descriptive")
DESCRIPTORS = ("together", "split")
SEEDS = (21, 22)
BUDGET = 2400

NAMES = ("Alder", "Briar", "Cedar", "Delta", "Elder", "Finch", "Garnet",
         "Hazel", "Indigo", "Juniper", "Kestrel", "Laurel", "Marlow",
         "Nectar", "Orchid", "Plover", "Quartz", "Rowan")
ALIASES = ("Apricot Lane", "Brass Harbour", "Cobalt Orchard", "Dove Terrace",
           "Ember Court", "Frost Meadow", "Ginger Path", "Honey Bridge",
           "Iron Garden", "Jade Square", "Khaki Hill", "Linen Wharf",
           "Mauve Avenue", "Navy Passage", "Ochre Grove", "Pearl Canal",
           "Rose Landing", "Slate Road")
ATTRIBUTES = tuple(itertools.product(
    ("field surveys", "laboratory reviews", "media processing"),
    ("weekday window", "overnight window"),
))
NOTES = (
    "Record ownership: the coordinator signs a proposed revision before the "
    "operator installs it. The proposal and its approval remain linked. A "
    "pending revision does not change the currently published allocation.",
    "Handover procedure: the departing operator records unfinished work and "
    "the receiving colleague acknowledges it. Keep the reference identifier "
    "with the handover so later reviewers can distinguish separate records.",
    "Evidence retention: retain the original observation and any subsequent "
    "correction. A correction identifies its author and reason. The reviewer "
    "must be able to recover the sequence in which observations were recorded.",
    "Revision archive: preserve superseded source text under its prior version "
    "identifier. Historical reviews use the version effective at the event. "
    "Current work uses the approved current source, not an archived draft.",
    "Review responsibilities: distinguish the observer from the reviewer. "
    "Both roles remain visible in the record. Finishing a review confirms "
    "what was checked; it does not create another allocation entitlement.",
    "Discrepancy procedure: record the conflicting observations with their "
    "provenance. The next reviewer receives that evidence. An informal note "
    "does not silently replace the separately approved operating rule.",
    "Reference handling: a link may point to another source holding a value "
    "entry. Follow the published reference without transferring neighbouring "
    "entries. Similar titles do not make records interchangeable.",
    "Installation evidence: keep the proposed change, approval and observed "
    "installation outcome together. An accepted proposal is not by itself "
    "proof that the operating source now contains the proposed revision.",
)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _records(seed: int) -> list[dict]:
    """Make latent public facts before selecting any query target."""
    rng = random.Random(20261118000 + seed)
    names = rng.sample(NAMES, 6)
    aliases = rng.sample(ALIASES, 12)
    identifiers = rng.sample(range(100000, 999999), 6)
    attrs = list(ATTRIBUTES)
    rng.shuffle(attrs)
    sizes = [4, 4, 8, 8, 12, 12]
    rng.shuffle(sizes)
    thresholds = rng.sample(range(40, 201, 20), 6)
    lows = rng.sample(range(12, 47), 6)
    # Disjoint low/high ranges and unique highs make the maximum unambiguous.
    highs = rng.sample(range(62, 109), 6)
    return [{
        "source": f"corpus/entry_{identifiers[i]}.txt",
        "entry": f"allocation-{identifiers[i]}",
        "title": f"{names[i]} resource allocation record",
        "aliases": aliases[2*i:2*i+2],
        "attributes": attrs[i], "threshold": thresholds[i],
        "low": lows[i], "high": highs[i],
        "review_interval": rng.randrange(2, 23), "block_count": sizes[i],
    } for i in range(6)]


def _corpus(seed: int, structure: str, descriptor: str) -> list[dict]:
    records = _records(seed)
    cross = structure == "cross_source_sparse"
    # A public condition links to a value entry in an existing source. Every
    # source stores exactly one value entry in either locality condition.
    for i, record in enumerate(records):
        record["value_source"] = records[(i+1) % 6]["source"] if cross else record["source"]
        record["identity_id"] = record["entry"] + "-identity"
        record["condition_id"] = record["entry"] + "-condition"
        record["value_id"] = record["entry"] + "-value"
    for i, owner in enumerate(records):
        activity, window = owner["attributes"]
        header = (f"Title: {owner['title']}\nAliases: {'; '.join(owner['aliases'])}\n"
                  "These public names identify the same resource record. "
                  "Its applicability, condition and referenced allocation "
                  "entry are separate statements that retain their own roles.")
        if descriptor == "split":
            header += f"\nApplicability: activity = {activity}."
        fields = f"work window = {window}."
        if descriptor == "together":
            fields = f"activity = {activity}; " + fields
        condition = (
            "Applicability: " + fields + " "
            f"An observed workload of at least {owner['threshold']} units "
            "uses the extended allocation band; a smaller workload uses "
            "the basic allocation band. Apply this record's threshold "
            "independently before combining results from different records.\n"
            f"Allocation reference: {owner['value_source']}#{owner['entry']}."
        )
        value_owner = records[(i-1) % 6] if cross else owner
        value = (
            f"Allocation entry: {value_owner['entry']}. "
            f"The basic allocation band provides {value_owner['low']} capacity units. "
            f"The extended allocation band provides {value_owner['high']} capacity units. "
            "These are alternative values for one observation. Their sum is "
            "not a third band; select the band named by the referring record."
        )
        interval = (
            f"The completed observation is reviewed within {owner['review_interval']} "
            "hours. This administrative interval begins after the observation "
            "is recorded. It is not part of the workload and does not add "
            "capacity units to either allocation band."
        )
        bodies = [header, condition, value, interval] + list(NOTES[:owner["block_count"]-4])
        ids = [owner["identity_id"], owner["condition_id"], value_owner["value_id"],
               owner["entry"]+"-review"] + [owner["entry"]+f"-note-{j}" for j in range(owner["block_count"]-4)]
        texts = [f"Source: {owner['source']}\n{body}\n" for body in bodies]
        full = "".join(texts)
        version = _hash(full)
        owner.update({"text": full, "version": version,
                      "blocks": [{"id": bid, "source": owner["source"],
                                  "version": version, "text": text}
                                 for bid, text in zip(ids, texts)]})
    return records


def _reference(record: dict, reference: str) -> str:
    if reference == "named":
        return record["title"]
    if reference == "alias":
        return f'the record publicly called "{record["aliases"][0]}"'
    activity, window = record["attributes"]
    return f"the record for {activity} in the {window}"


def make_case(operation: str, structure: str, reference: str,
              descriptor: str, seed: int) -> dict:
    if (operation not in OPERATIONS or structure not in STRUCTURES or
            reference not in REFERENCES or descriptor not in DESCRIPTORS or seed not in SEEDS):
        raise ValueError("Case is outside the fixed structural design")
    records = _corpus(seed, structure, descriptor)
    qrng = random.Random(20261119000 + seed)
    targets = qrng.sample(records, 6 if structure == "local_dense" else 3)
    loads = [record["threshold"] + (-3, 0, 4)[i % 3]
             for i, record in enumerate(targets)]
    lines, conditions = [], []
    for i, (record, load) in enumerate(zip(targets, loads), 1):
        ref = _reference(record, reference)
        if operation == "direct_low":
            lines.append(f"{i}. For {ref}, report its basic allocation band value.")
            selected = record["low"]
        else:
            lines.append(f"{i}. For {ref}, the observed workload is {load} units.")
            selected = record["high"] if load >= record["threshold"] else record["low"]
        conditions.append({
            "item": i, "source": record["source"], "value_source": record["value_source"],
            "entry": record["entry"], "observed_load": load if operation != "direct_low" else None,
            "public_threshold": record["threshold"],
            "high_band": load >= record["threshold"] if operation != "direct_low" else False,
            "selected_value": selected, "low_value": record["low"], "high_value": record["high"],
        })
    if operation == "sum":
        instruction = ("Use each record's own condition and referenced allocation "
                       "entry to select its applicable capacity units, then add "
                       "the selected values. Return exactly: total_allocation=<number>.")
        answer = f"total_allocation={sum(c['selected_value'] for c in conditions)}"
    elif operation == "maximum":
        instruction = ("Use each record's own condition and referenced allocation "
                       "entry to select its applicable capacity units. Report all "
                       "selected values in query order, then identify the numbered "
                       "item with the largest value. Return exactly: "
                       "allocations=<comma-separated numbers>; "
                       "maximum_item=<item number>; allocation=<number>.")
        winner = max(conditions, key=lambda c: c["selected_value"])
        selected_values = ",".join(str(c["selected_value"]) for c in conditions)
        answer = (f"allocations={selected_values}; maximum_item={winner['item']}; "
                  f"allocation={winner['selected_value']}")
    else:
        instruction = ("Return the basic allocation band value for every numbered "
                       "item in query order. Do not apply workload thresholds or "
                       "combine the entries. Return exactly: allocations=<comma-separated numbers>.")
        answer = "allocations=" + ",".join(str(c["selected_value"]) for c in conditions)
    question = "Evaluate the numbered records:\n" + "\n".join(lines) + "\n" + instruction

    # These labels are for offline measurement only. Condition clauses are
    # necessary for conditional operations, descriptive identities, or an
    # explicit cross-source reference. Split descriptors also need the header
    # body, which an identity-only navigation directory cannot reconstruct.
    need_condition = operation != "direct_low" or reference == "descriptive" or structure == "cross_source_sparse"
    fact_ids = sorted(r["value_id"] for r in targets)
    decision_ids = sorted(r["condition_id"] for r in targets) if need_condition else []
    descriptor_ids = sorted(r["identity_id"] for r in targets) if reference == "descriptive" and descriptor == "split" else []
    evidence_ids = sorted(set(fact_ids + decision_ids + descriptor_ids))
    identities = sorted(r["source"] for r in targets) if reference != "descriptive" else []
    headers = [r["identity_id"] for r in targets] if identities else []
    blocks = [b for r in records for b in r["blocks"]]
    sources = [{k: r[k] for k in ("source", "version", "text")} for r in records]
    random.Random(20261120000 + seed).shuffle(blocks)
    random.Random(20261121000 + seed).shuffle(sources)
    return {
        "id": f"structural-{operation}-{structure}-{reference}-{descriptor}-s{seed}",
        "schema": SCHEMA, "seed": seed, "budget": BUDGET,
        "factors": {"operation": operation, "structure": structure,
                    "reference": reference, "descriptor_placement": descriptor,
                    "task_type": "structural_evidence", "target_count": len(targets)},
        "question": question, "blocks": blocks, "sources": sources,
        "evaluator": {
            "fact_ids": fact_ids, "decision_ids": decision_ids,
            "descriptor_ids": descriptor_ids, "evidence_ids": evidence_ids,
            "required_ids": sorted(set(evidence_ids+headers)),
            "identity_sources": identities,
            "query_target_sources": [r["source"] for r in targets],
            "descriptor_constraints": [{"source": r["source"], "attributes": {
                "activity": r["attributes"][0], "work window": r["attributes"][1]}}
                for r in targets] if reference == "descriptive" else [],
            "conditions": conditions, "answer": answer,
            "source_block_counts": {r["source"]: r["block_count"] for r in records},
            "dependency_pairs": [{"condition_id": r["condition_id"], "value_id": r["value_id"],
                                  "condition_source": r["source"], "value_source": r["value_source"]}
                                 for r in targets] if operation != "direct_low" or structure == "cross_source_sparse" else [],
            "coverage_note": "evidence_ids includes non-directory descriptor evidence; identity_sources may be resolved by the common public title/alias directory. Complete coverage is not model accuracy.",
        },
    }


def build_cases() -> list[dict]:
    """All 108 fixed cases, without examining any selector or model output."""
    return [make_case(*args) for args in itertools.product(
        OPERATIONS, STRUCTURES, REFERENCES, DESCRIPTORS, SEEDS)]


def public_case(case: dict) -> dict:
    """A deliberate boundary for consumers; no hidden labels or factors."""
    return {"question": case["question"],
            "blocks": [{k: b[k] for k in ("source", "version", "text")} for b in case["blocks"]],
            "sources": [{k: s[k] for k in ("source", "version", "text")} for s in case["sources"]]}
