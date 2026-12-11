"""Constructed development tasks for a frozen source-group selector screen.

This is a synthetic mechanism test, not a natural benchmark or held-out proof
of generalization. Generation never imports, calls, or inspects a selector.
Every factorial cell and seed is retained regardless of its eventual result.
Public blocks and private evaluation labels are separate. Source identity is
present in every block and available equally to all experimental arms.
"""

from __future__ import annotations

import hashlib
import itertools
import random


SCHEMA = "source-cohesion-synthetic-v1"
SEEDS = tuple(range(8))
BUDGETS = (1200, 2400, 4800)
PLAN_NAMES = (
    "Aster", "Birch", "Cobalt", "Dahlia", "Ember", "Fennel", "Garnet",
    "Hazel", "Indigo", "Juniper", "Kestrel", "Laurel", "Maple", "Nectar",
    "Orchid", "Pebble", "Quartz", "Rowan", "Saffron", "Topaz", "Umber",
    "Violet", "Willow", "Yarrow",
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _make_case(seed: int, cohesion: str, distractors: str, titles: str,
               budget: int, *, small: bool = False) -> dict:
    # Factors intentionally do not affect random factual values or file IDs.
    # Paired conditions therefore change organization/wording, not answers.
    rng = random.Random(2026110500 + seed)
    names = rng.sample(PLAN_NAMES, 6)
    source_suffixes = rng.sample(range(100000, 999999), 6)
    prices = rng.sample(range(17, 176), 6)
    durations = rng.sample(range(2, 18), 6)
    source_order = list(range(6))
    rng.shuffle(source_order)
    if small:
        source_order = [i for i in source_order if i in (0, 1)]
    selected = {0} if cohesion == "same_source" else {0, 1}
    records = []
    for i in source_order:
        source = f"corpus/policy_{source_suffixes[i]}.txt"
        name, price, duration = names[i], prices[i], durations[i]
        is_distractor = i not in selected
        label = f"Plan {name}. " if titles == "every_block" else ""
        header = (
            f"Plan {name}: archive delivery policy. This plan covers a sealed "
            "research package submitted through the archive desk. Charges and "
            "delivery timing are specified in the two clauses belonging to "
            "this source. Use this policy only for the named plan; another "
            "plan's terms do not apply. All prices are in USD."
        )
        if is_distractor and distractors == "strong":
            header = (
                f"Plan {name}: archive delivery cost and timing guide. This "
                "guide explains the price for one standard research package "
                "and the dispatch interval after acceptance. It is a separate "
                "plan with its own cost and timing clauses, not an amendment "
                "to another plan. All prices are in USD."
            )
        elif is_distractor:
            header = (
                f"Plan {name}: archive handling policy. This service records "
                "intake, checks the package seal, and arranges a handoff at "
                "the destination desk. The commercial terms appear in this "
                "source's numbered clauses. Each named plan is independent "
                "of the other available services. All prices are in USD."
            )
        cost = label + (
            f"Cost clause: the charge for one standard research package is {price} "
            "USD. The amount covers seal inspection, registration and one "
            "handoff. There is no additional registration fee for a standard "
            "package. Bulk consignments require a separate quote and do not "
            "change the single-package charge recorded here."
        )
        timing = label + (
            f"Timing clause: dispatch is scheduled {duration} business days after "
            "the archive desk accepts a standard research package. Acceptance "
            "day is day zero. Weekends and listed public holidays are excluded "
            "from that interval. This clause concerns dispatch, rather than "
            "the subsequent carrier journey to the receiving institution."
        )
        if is_distractor and distractors == "weak":
            cost = label + (
                f"Commercial clause: one consignment incurs a charge of {price} "
                "USD. Seal inspection and intake registration are included. "
                "There is no separate administrative surcharge for the "
                "ordinary service described here. Larger consignments have "
                "their own quotation process and do not alter this amount."
            )
            timing = label + (
                f"Scheduling clause: the handoff occurs after {duration} business "
                "days from acceptance at the archive desk. The acceptance "
                "date is day zero; weekends and public holidays are excluded. "
                "Carrier transit follows the handoff and is outside this "
                "interval. This is the ordinary service timetable."
            )
        texts = [f"Source: {source}\n{body}\n" for body in (header, cost, timing)]
        version = _digest("".join(texts))
        blocks = [
            {"id": f"{source_suffixes[i]}-{kind}", "source": source,
             "version": version, "text": text}
            for kind, text in zip(("header", "cost", "timing"), texts)
        ]
        records.append({"source": source, "version": version,
                        "text": "".join(texts), "blocks": blocks})
    time_plan = 0 if cohesion == "same_source" else 1
    if cohesion == "same_source":
        question = (
            f"For plan {names[0]}, what is the cost in USD for one standard "
            "research package and how many business days after acceptance "
            "until dispatch? Return exactly: cost_usd=<number>; "
            "dispatch_business_days=<number>."
        )
    else:
        question = (
            f"For plan {names[0]}, what is the cost in USD for one standard "
            f"research package? For plan {names[1]}, how many business days "
            "after acceptance until dispatch? Use the cost of the first plan "
            "and dispatch time of the second. Return exactly: "
            "cost_usd=<number>; dispatch_business_days=<number>."
        )
    required = {f"{source_suffixes[0]}-header", f"{source_suffixes[0]}-cost",
                f"{source_suffixes[time_plan]}-header",
                f"{source_suffixes[time_plan]}-timing"}
    if titles == "every_block":
        required = {x for x in required if not x.endswith('-header')}
    public_blocks = [b for record in records for b in record['blocks']]
    random.Random(506110200 + seed).shuffle(public_blocks)
    case_id = (f"s{seed:02d}-{cohesion}-{distractors}-{titles}-b{budget}"
               + ("-small" if small else ""))
    return {
        "id": case_id, "schema": SCHEMA, "seed": seed,
        "factors": {"cohesion": cohesion,
                    "distractors": distractors, "titles": titles,
                    "small_control": small},
        "budget": budget, "question": question,
        "blocks": public_blocks,
        "sources": [{k: r[k] for k in ("source", "version", "text")}
                    for r in records],
        "evaluator": {
            "required_ids": sorted(required),
            "answer": (f"cost_usd={prices[0]}; "
                       f"dispatch_business_days={durations[time_plan]}"),
            "coverage_note": (
                "Required factual clauses plus headers only when identity is "
                "absent from clauses. This is explicit support coverage, "
                "not model accuracy or proof of minimal necessity."
            ),
        },
    }


def build_cases(*, include_small_controls: bool = True) -> list[dict]:
    """Return all 192 factorial cases, plus eight no-pressure controls."""
    cases = [
        _make_case(seed, cohesion, distractors, titles, budget)
        for cohesion, distractors, titles, budget, seed in itertools.product(
            ("same_source", "cross_source"), ("weak", "strong"),
            ("header_only", "every_block"), BUDGETS, SEEDS)
    ]
    if include_small_controls:
        cases.extend(_make_case(seed, "cross_source", "weak", "every_block",
                                4800, small=True) for seed in SEEDS)
    assert len({c["id"] for c in cases}) == len(cases)
    return cases


def fixed_live_case_ids() -> list[str]:
    """Eight preselected cells: seed zero and the middle fixed budget.

    Selection depends only on declared factors; it never inspects screening
    results, required support coverage, model answers, or cost observations.
    """
    return [c["id"] for c in build_cases(include_small_controls=False)
            if c["seed"] == 0 and c["budget"] == 2400]
