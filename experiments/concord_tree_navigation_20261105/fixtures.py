"""Synthetic mechanism tasks for source-identity navigation experiments.

These 32 cases are constructed development stimuli, not natural benchmark
tasks. The four families deliberately vary source-level lexical concentration
and identity ambiguity. Wording depends on experimental roles, so templates
can correlate with relevance. Seeds vary names, values, paths and observation
order; they do not create independent task templates. Generation never calls
a selector, reads experiment results, or filters examples by performance.

Every source has one public ``Title: <identity>`` line in its header block.
All arms may extract that same identity. Answers and required-support labels
are confined to evaluator, which must not enter selection or model requests.
"""

from __future__ import annotations

import hashlib
import random


SCHEMA = "source-navigation-synthetic-v1"
FAMILIES = ("branch_consensus", "isolated_clause", "cross_source", "similar_names")
SEEDS = tuple(range(8))
BUDGET = 2400
NAMES = ("Alder", "Bracken", "Cairn", "Dunlin", "Esker", "Fjord", "Gannet",
         "Hawthorn", "Ibis", "Larch", "Moraine", "Nacre", "Osprey", "Plover",
         "Reed", "Sorrel", "Tern", "Wren", "Yew", "Zephyr")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _station(identity: str, capacity: int, reserve: int, target: bool) -> tuple[str, str, str]:
    header = (
        f"Title: {identity}\n"
        "This station stores sealed specimen racks during laboratory transfer. "
        "The approved rack capacity and battery reserve are described in its "
        "operating clauses. The two limits refer to normal service with the "
        "inspection door shut; transport and cleaning procedures are separate."
    )
    a = (f"The approved rack capacity is {capacity} occupied positions. Each rack "
         "must sit within its numbered guide and leave the rear airflow channel "
         "clear. Count occupied guides rather than specimen tubes. Empty racks "
         "may remain installed, but operators must not stack a second rack on "
         "top of an occupied guide.")
    b = (f"The battery reserve is {reserve} hours after mains loss. This duration "
         "applies after a complete charge and with the door shut. An alarm "
         "signals transfer to battery power. Opening the chamber for an "
         "extended inspection invalidates that duration; specimens should then "
         "be moved to another inspected chamber.")
    if not target:
        header = (
            f"Title: {identity}\n"
            "Operating guide for approved rack capacity and battery reserve "
            "during specimen storage: rack capacity determines the number of "
            "occupied positions, while battery reserve determines the hours "
            "available after mains loss. The two following clauses give this "
            "station's figures and handling conditions."
        )
        a = (f"The chamber provides {capacity} numbered guides for loaded holders. "
             "Each holder occupies one guide. Operators must keep the rear "
             "airflow path clear and may not stack containers. An empty holder "
             "can remain in its guide between transfers. Count holders, rather "
             "than tubes, when preparing the chamber for an incoming delivery.")
        b = (f"A fully charged auxiliary supply lasts {reserve} hours without "
             "external electricity. Keep the inspection door shut throughout "
             "that interval. The alarm indicates the supply change. Extended "
             "inspection requires transferring the contents to another chamber "
             "whose operating status has been checked by the shift supervisor.")
    return header, a, b


def _ferry(identity: str, mass: int, opening: int, target: bool) -> tuple[str, str, str]:
    header = (
        f"Title: {identity}\n"
        "Passenger information for this named ferry route. The booklet covers "
        "boarding checks and facilities at the departure quay. Each route has "
        "its own operating conditions; a ticket valid on another route does "
        "not transfer these conditions. The current sailing notice determines "
        "whether a service is running."
    )
    a = (f"The maximum permitted cabin bag mass is {mass} kg per passenger. "
         "The cabin bag must fit beneath a seat without obstructing the aisle. "
         "Weigh the packed bag at the departure quay. Mobility equipment is "
         "handled separately. Staff may ask for a bag to be moved to the hold "
         "when safe seating space is unavailable.")
    b = (f"The quay refreshment kiosk opens {opening} minutes before the first "
         "scheduled departure. Payment is accepted at the counter. Purchased "
         "drinks must remain sealed until boarding is complete. The kiosk "
         "does not sell sailing tickets or process amendments; those requests "
         "must be taken to the separate passenger information window.")
    if not target:
        header = (
            f"Title: {identity}\n"
            "Cabin travel information for this ferry route. Passenger bags "
            "are checked before boarding, and the packed mass is assessed at "
            "the quay. The operating clauses describe the permitted cabin "
            "allowance and the terminal facilities. Other routes publish their "
            "own conditions in separate information sheets."
        )
        b = (f"Bags awaiting the cabin mass check can be left at the staffed "
             f"inspection desk from {opening} minutes before departure. Keep "
             "the sailing ticket with you. This desk holds items only while "
             "the passenger is present; it is not overnight storage. After "
             "inspection, permitted cabin items are carried aboard by the owner.")
    return header, a, b


def _gallery(identity: str, humidity: int, lux: int) -> tuple[str, str, str]:
    return (
        f"Title: {identity}\n"
        "Conservation settings for this named display gallery. The room "
        "contains mixed loan objects, so staff should apply the environmental "
        "limits recorded in this source rather than settings used elsewhere "
        "in the museum. Environmental monitors are checked at opening and "
        "again before the final public admission.",
        f"The relative humidity ceiling is {humidity} percent. Read the monitor "
        "beside the central display case, away from the external entrance. "
        "Record an excursion in the gallery log and notify the conservation "
        "desk. Do not alter a loan case seal during a routine room check; "
        "case-level corrections require the conservator's attendance.",
        f"The illuminance ceiling is {lux} lux at the object surface. Take "
        "measurements after the exhibit lighting has settled and avoid "
        "casting a shadow over the sensor. Portable work lights must be "
        "removed before admission. The ceiling applies to displayed objects, "
        "not emergency exit signs or the staff preparation room.",
    )


def _router(identity: str, port: int, delay: int) -> tuple[str, str, str]:
    return (
        f"Title: {identity}\n"
        "Hardware service sheet for the exact model named above. Similar "
        "suffixes identify different control boards and their settings must "
        "not be combined. The administration listener and recovery interval "
        "below apply to the factory firmware. Record an installed firmware "
        "change before applying any superseding release instructions.",
        f"The administration listener uses TCP port {port}. It accepts "
        "connections only from the maintenance interface while service mode "
        "is enabled. This value does not identify the ordinary traffic port. "
        "After leaving service mode, verify that the maintenance interface "
        "is disconnected before returning the unit to its equipment rack.",
        f"The recovery interval is {delay} seconds after stable power returns. "
        "Wait for that interval before reconnecting the upstream cable. The "
        "status lamp can illuminate earlier during the hardware check; that "
        "signal alone does not end the recovery interval. If the lamp remains "
        "dark, use the separately documented hardware inspection procedure.",
    )


def make_case(family: str, seed: int) -> dict:
    if family not in FAMILIES or seed not in SEEDS:
        raise ValueError("Unknown frozen family or seed")
    rng = random.Random(20261105600 + seed)
    names = rng.sample(NAMES, 6)
    suffixes = rng.sample(range(100000, 999999), 6)
    a_values = rng.sample(range(23, 83), 6)
    b_values = rng.sample(range(7, 39), 6)
    if family == "branch_consensus":
        identities = [f"{n} specimen station" for n in names]
        bodies = [_station(identities[i], a_values[i], b_values[i], i == 0)
                  for i in range(6)]
        question = (f"For {identities[0]}, give the approved rack capacity in "
                    "occupied positions and the battery reserve in hours. "
                    "Return exactly: racks=<number>; reserve_hours=<number>.")
        facts = ((0, "a"), (0, "b"))
        answer = f"racks={a_values[0]}; reserve_hours={b_values[0]}"
    elif family == "isolated_clause":
        identities = [f"{n} ferry route" for n in names]
        bodies = [_ferry(identities[i], a_values[i], b_values[i], i == 0)
                  for i in range(6)]
        question = (f"What is the maximum permitted cabin bag mass on the "
                    f"{identities[0]}? Return exactly: cabin_kg=<number>.")
        facts = ((0, "a"),)
        answer = f"cabin_kg={a_values[0]}"
    elif family == "cross_source":
        identities = [f"{n} gallery" for n in names]
        b_values = rng.sample(range(80, 301), 6)
        bodies = [_gallery(identities[i], a_values[i], b_values[i]) for i in range(6)]
        question = (f"Give the relative humidity ceiling in percent for "
                    f"{identities[0]} and the illuminance ceiling in lux for "
                    f"{identities[1]}. Return exactly: humidity_pct=<number>; "
                    "illuminance_lux=<number>.")
        facts = ((0, "a"), (1, "b"))
        answer = f"humidity_pct={a_values[0]}; illuminance_lux={b_values[1]}"
    else:
        brand = names[0]
        identities = [f"{brand} {model}" for model in
                      ("R2", "R2 Plus", "R2 Pro", "R3", "R3 Plus", "R3 Pro")]
        rng.shuffle(identities)
        a_values = rng.sample((443, 7443, 8008, 8080, 8181, 8443, 8888, 9443), 6)
        bodies = [_router(identities[i], a_values[i], b_values[i]) for i in range(6)]
        question = (f"For the exact device model {identities[0]}, give the TCP "
                    "port used by the administration listener and the recovery "
                    "interval in seconds. Return exactly: admin_port=<number>; "
                    "recovery_seconds=<number>.")
        facts = ((0, "a"), (0, "b"))
        answer = f"admin_port={a_values[0]}; recovery_seconds={b_values[0]}"
    sources, blocks = [], []
    for i, parts in enumerate(bodies):
        source = f"corpus/reference_{suffixes[i]}.txt"
        texts = [f"Source: {source}\n{text}\n" for text in parts]
        full = "".join(texts)
        version = _hash(full)
        for kind, text in zip(("header", "a", "b"), texts):
            blocks.append({"id": f"{suffixes[i]}-{kind}", "source": source,
                           "version": version, "text": text})
        sources.append({"source": source, "version": version, "text": full})
    random.Random(20261105700 + seed).shuffle(blocks)
    random.Random(20261105800 + seed).shuffle(sources)
    fact_ids = sorted(f"{suffixes[i]}-{kind}" for i, kind in facts)
    identity_indices = sorted({i for i, _ in facts})
    header_ids = [f"{suffixes[i]}-header" for i in identity_indices]
    return {
        "id": f"navigation-{family}-s{seed:02d}", "schema": SCHEMA,
        "seed": seed, "factors": {"family": family}, "budget": BUDGET,
        "question": question, "blocks": blocks, "sources": sources,
        "evaluator": {
            "required_ids": sorted(fact_ids + header_ids),
            "fact_ids": fact_ids,
            "identity_sources": [f"corpus/reference_{suffixes[i]}.txt"
                                 for i in identity_indices],
            "answer": answer,
            "coverage_note": (
                "For navigation arms require all fact_ids plus public "
                "identities for identity_sources, whether carried in retained "
                "header text or an equally available navigation directory. "
                "Support coverage is not measured model answer accuracy."
            ),
        },
    }


def build_cases() -> list[dict]:
    """Four predefined mechanism families, every one of eight fixed seeds."""
    return [make_case(family, seed) for family in FAMILIES for seed in SEEDS]


def fixed_live_case_ids() -> list[str]:
    """One fixed seed in each family, chosen without model or selector output."""
    return [make_case(family, 0)["id"] for family in FAMILIES]
