"""Synthetic documents for narrow and distributed evidence demands.

Three domains x four task types x two fixed seeds produce 24 base cases.
All six source records are generated before targets are independently chosen.
Every record uses the same domain templates; there is no target/distractor
text switch. Four/eight/twelve-block documents are assigned independently of
the query. Extra blocks describe distinct operating procedures, not repeated
padding. Seeds vary records and ordering, not the underlying task templates.

This is a constructed development benchmark, not real deployment guidance.
No numerical value represents an external standard. No selector, prior
experiment outcome or model is called while constructing the cases. All
answers and target labels remain in evaluator. Header identity/alias text is
public. Applicability and conditional-rule text is separate public evidence.
"""

from __future__ import annotations

import hashlib
import itertools
import random


SCHEMA = "tree-frontier-synthetic-v1"
DOMAINS = ("database_connections", "warehouse_packing", "media_archiving")
TASK_TYPES = ("compare", "conditional", "single", "distributed")
SEEDS = (0, 1)
BUDGET = 2400
NAMES = ("Acorn", "Bramble", "Clover", "Driftwood", "Elm", "Flint", "Grove",
         "Heather", "Iris", "Jasper", "Kelp", "Linden", "Marsh", "Nutmeg",
         "Opal", "Pine", "Quill", "Rush", "Spruce", "Thistle")
ALIASES = ("Amber Crossing", "Bright Wharf", "Cloud Stair", "Dusk Avenue",
           "Evening Porch", "Fresh Harbor", "Granite Way", "Hidden Garden",
           "Island Court", "Juniper Walk", "Kindred Gate", "Lemon Terrace",
           "Morning Bend", "New Passage", "Open Meadow", "Pebble Arch",
           "Quiet Landing", "Red Canal", "Stone Bridge", "Tall Pier",
           "Upper Lane", "Violet Corner", "Winter Square", "Young Brook")


SPECS = {
    "database_connections": {
        "title_suffix": "connection profile",
        "attribute_keys": ("application", "site"),
        "attributes": (("ticketing", "inventory", "staff directory"),
                       ("western computing room", "eastern computing room")),
        "a_key": "pool_limit", "b_key": "connect_timeout_seconds",
        "a_ask": "the standard-mode connection-pool limit",
        "b_ask": "the connection timeout in seconds",
        "load_label": "pending connection requests",
    },
    "warehouse_packing": {
        "title_suffix": "packing procedure",
        "attribute_keys": ("item class", "handling arrangement"),
        "attributes": (("ceramic items", "fabric rolls", "printed leaflets"),
                       ("staffed packing bench", "automated packing line")),
        "a_key": "batch_cartons", "b_key": "staging_minutes",
        "a_ask": "the standard-mode carton limit per batch",
        "b_ask": "the staging interval in minutes",
        "load_label": "pending cartons",
    },
    "media_archiving": {
        "title_suffix": "archive workflow",
        "attribute_keys": ("collection kind", "storage destination"),
        "attributes": (("interview recordings", "training videos", "product photographs"),
                       ("primary archive", "secondary archive")),
        "a_key": "batch_objects", "b_key": "integrity_hours",
        "a_ask": "the standard-mode object limit per batch",
        "b_ask": "the integrity-check interval in hours",
        "load_label": "pending objects",
    },
}


EXTRAS = {
    "database_connections": (
        "Authentication: credentials are issued to a service account. Operators must not copy a personal login into the worker configuration. Record the credential reference in the change log; the secret itself belongs in the credential store.",
        "Health probes use a separate diagnostic connection and release it after checking the server response. A successful probe confirms reachability, not application correctness. Inspect the application log when a user-facing transaction fails.",
        "Connection logs retain the request identifier and failure category. They must not include passwords or full customer records. Use the identifier to connect an application event with its corresponding server-side diagnostic entry.",
        "Certificate replacement requires a maintenance record naming the issuer and expiry date. Verify the trust chain before opening normal traffic. A changed certificate does not automatically authorise a different database endpoint.",
        "Rollback restores the previously approved endpoint and credential reference. Keep the failed change record for diagnosis. Before resuming traffic, verify that the prior endpoint remains reachable and serves the intended application database.",
        "Session cleanup rolls back an unfinished transaction before a connection is returned for reuse. The client must not inherit another request's transaction state. Report a cleanup failure instead of returning that session to normal traffic.",
        "Capacity reviews use the observed queue depth and completed transaction count. A reviewer records the observation window and proposed change. The review record does not itself modify any operating value in the approved profile.",
        "The application owner approves changes to this record. The platform operator records their installation and the verification outcome. A handover must identify any unresolved incident so the next operator can continue diagnosis.",
    ),
    "warehouse_packing": (
        "Packaging inspection checks that carton seams are intact and cushioning matches the item type. Damaged packaging is replaced before closure. Record the replacement reason against the consignment rather than reusing an unreadable inspection label.",
        "Label placement keeps the address and tracking marks visible on the exterior. Do not cover an older tracking mark with transparent tape and leave it readable. Superseded labels are removed before the carton reaches the dispatch lane.",
        "The weighing station records the packed carton mass. Staff compare the displayed value with the dispatch record before sealing the record. A mismatch is investigated at the station; an estimate from an unpacked item is not substituted.",
        "Fragile components receive individual cushioning and are separated from rigid accessories. This handling step does not alter the identity of the packing procedure. The inspection record should describe missing protection before the carton is closed.",
        "The handoff checklist identifies the receiving dispatch lane and records the transfer time. A carton remains assigned to the packing station until the receiving operator accepts it. An unacknowledged transfer must remain visible in the station log.",
        "A damaged item is moved to the inspection area with its consignment identifier attached. Staff preserve the packaging for investigation. It must not be silently replaced by an item belonging to another order merely to complete a batch.",
        "Cleaning removes loose packaging and checks the path to the emergency exit. Unused materials return to labelled storage. The next shift verifies that tools are accounted for before starting another packing session at the station.",
        "Procedure changes require a dated revision entry and a named approver. Staff retain the prior revision for incident review. A verbal instruction during a shift does not automatically replace the approved values in the recorded procedure.",
    ),
    "media_archiving": (
        "Object identification preserves the original catalogue identifier during ingestion. File names may change for storage compatibility, but the mapping is recorded. A new storage name must not be interpreted as proof that the underlying object is new.",
        "Metadata inspection checks the declared format and provenance fields. Incomplete descriptive metadata is recorded for follow-up. Staff must not invent an author, date or licence merely to make an object pass an intake completeness check.",
        "Checksum comparison uses the recorded algorithm and compares the source with the stored copy. A discrepancy is retained as an incident. Replacing the recorded source checksum with the destination checksum would remove the evidence of that discrepancy.",
        "Access control separates catalogue browsing from object retrieval. Granting a colleague access to catalogue descriptions does not grant access to every stored object. Permission changes are recorded against the relevant collection role.",
        "A restoration exercise records the selected object identifiers and verifies the recovered bytes. An operator reports inaccessible objects individually. A successful catalogue lookup is not sufficient evidence that the object payload was restored.",
        "Format conversion keeps the input object's identity in the provenance record. The converted derivative is separately identified. Reviewers can then distinguish a migrated representation from an unchanged copy of the originally submitted file.",
        "The transfer log records the submitting system, receiving destination and outcome. Failed transfers remain in the log for diagnosis. Operators should verify that a retransmission concerns the same version before linking it to the prior record.",
        "Collection owners approve changes to this workflow and record the intended effective date. Archive staff verify the installation outcome. Pending approval does not change the current operating values or remove unresolved integrity incidents.",
    ),
}


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _base_bodies(domain: str, record: dict) -> tuple[str, ...]:
    spec = SPECS[domain]
    header = (
        f"Title: {record['title']}\nAliases: {'; '.join(record['aliases'])}\n"
        "These names identify the same approved record. Applicability and "
        "operating values are stated in separate clauses. Another record's "
        "limits do not apply merely because its subject is similar."
    )
    ka, kb = spec["attribute_keys"]
    va, vb = record["attributes"]
    scope = (
        f"Applicability: {ka} = {va}; {kb} = {vb}. "
        f"Use accelerated mode when the number of {spec['load_label']} is at "
        f"least {record['threshold']}; otherwise use standard mode. Both "
        "applicability fields must match before this mode rule is used."
    )
    a, accelerated, b = record["a"], record["accelerated"], record["b"]
    if domain == "database_connections":
        fact_a = (f"The connection-pool limit is {a} in standard mode and "
                  f"{accelerated} in accelerated mode. Count open application "
                  "connections, including idle reusable connections. Waiting "
                  "requests do not occupy a pool slot until a connection opens.")
        fact_b = (f"The connection timeout is {b} seconds. Measure it from the "
                  "start of an attempt to open a connection. It applies in "
                  "both operating modes and does not specify how long an "
                  "already established application query may run.")
    elif domain == "warehouse_packing":
        fact_a = (f"The carton limit per batch is {a} in standard mode and "
                  f"{accelerated} in accelerated mode. Count sealed cartons "
                  "ready for handoff, not individual products. Close the batch "
                  "record before beginning another batch at the same station.")
        fact_b = (f"The staging interval is {b} minutes before dispatch handoff. "
                  "Start the interval after the final carton is sealed. The "
                  "same interval applies in both operating modes. Packing "
                  "time before sealing is outside this staging interval.")
    else:
        fact_a = (f"The object limit per batch is {a} in standard mode and "
                  f"{accelerated} in accelerated mode. Count independently "
                  "identified catalogue objects, not their component files. "
                  "An object split across several files still occupies one "
                  "place in the batch.")
        fact_b = (f"The integrity-check interval is {b} hours after successful "
                  "ingestion. Record that check separately from the initial "
                  "transfer verification. The interval applies in either "
                  "operating mode and does not change the batch object limit.")
    return header, scope, fact_a, fact_b


def _corpus(domain: str, seed: int) -> list[dict]:
    index = DOMAINS.index(domain)
    rng = random.Random(20261108000 + index*100 + seed)
    spec = SPECS[domain]
    names = rng.sample(NAMES, 6)
    aliases = rng.sample(ALIASES, 12)
    paths = rng.sample(range(100000, 999999), 6)
    attrs = list(itertools.product(*spec["attributes"]))
    rng.shuffle(attrs)
    sizes = [4, 4, 8, 8, 12, 12]
    rng.shuffle(sizes)
    a_values = rng.sample(range(12, 73), 6)
    b_values = rng.sample(range(5, 49), 6)
    thresholds = rng.sample(range(90, 301), 6)
    records = []
    for i in range(6):
        record = {
            "title": f"{names[i]} {spec['title_suffix']}",
            "aliases": (aliases[2*i], aliases[2*i+1]),
            "attributes": attrs[i], "a": a_values[i], "b": b_values[i],
            "accelerated": a_values[i]+rng.randrange(9, 31),
            "threshold": thresholds[i], "source": f"corpus/reference_{paths[i]}.txt",
            "block_count": sizes[i],
        }
        bodies = list(_base_bodies(domain, record))+list(EXTRAS[domain][:sizes[i]-4])
        kinds = ["header", "scope", "a", "b"] + [f"note{j+1}" for j in range(sizes[i]-4)]
        texts = [f"Source: {record['source']}\n{body}\n" for body in bodies]
        full = "".join(texts)
        version = _hash(full)
        record.update({"text": full, "version": version,
            "blocks": [{"id": f"{paths[i]}-{kind}", "source": record["source"],
                        "version": version, "text": text}
                       for kind, text in zip(kinds, texts)]})
        records.append(record)
    return records


def _description(domain: str, record: dict) -> str:
    a, b = record["attributes"]
    if domain == "database_connections":
        return f"the profile for {a} in the {b}"
    if domain == "warehouse_packing":
        return f"the procedure for {a} at the {b}"
    return f"the workflow for {a} stored in the {b}"


def make_case(domain: str, task_type: str, seed: int) -> dict:
    if domain not in DOMAINS or task_type not in TASK_TYPES or seed not in SEEDS:
        raise ValueError("Unknown frozen case condition")
    records = _corpus(domain, seed)
    index = DOMAINS.index(domain)
    # Query selection begins only after all public source documents exist.
    qrng = random.Random(20261109000 + index*100 + seed)
    targets = qrng.sample(records, 3)
    first, second, third = targets
    spec = SPECS[domain]
    ka, kb = spec["a_key"], spec["b_key"]
    condition = None
    if task_type == "compare":
        used = [first, second]
        question = (
            f"Give {spec['a_ask']} for {first['title']} and {spec['b_ask']} for "
            f"the record publicly called \"{second['aliases'][0]}\". Return "
            f"exactly: {ka}=<number>; {kb}=<number>."
        )
        facts = [(first, "a"), (second, "b")]
        answer = f"{ka}={first['a']}; {kb}={second['b']}"
    elif task_type == "conditional":
        used = [first]
        accelerated = bool((index+seed) % 2)
        offset = qrng.randrange(5, 26)
        load = first["threshold"] + (offset if accelerated else -offset)
        ask = spec["a_ask"].replace("standard-mode ", "")
        question = (
            f"For {_description(domain, first)}, there are {load} "
            f"{spec['load_label']}. Under the applicable mode rule, give "
            f"{ask}. Return exactly: {ka}=<number>."
        )
        facts = [(first, "a")]
        answer = f"{ka}={first['accelerated'] if accelerated else first['a']}"
        condition = {"source": first["source"], "observed_load": load,
                     "public_threshold": first["threshold"],
                     "comparison": "at least", "mode": "accelerated" if accelerated else "standard"}
    elif task_type == "single":
        used = [first]
        question = (
            f"For {first['title']}, give {spec['a_ask']} and {spec['b_ask']}. "
            f"Return exactly: {ka}=<number>; {kb}=<number>."
        )
        facts = [(first, "a"), (first, "b")]
        answer = f"{ka}={first['a']}; {kb}={first['b']}"
    else:
        used = [first, second, third]
        question = (
            f"Add {spec['a_ask']} across these three records: "
            f"{first['title']}; the public alias \"{second['aliases'][0]}\"; "
            f"and {third['title']}. Include each record once. Return exactly: "
            f"total_{ka}=<number>."
        )
        facts = [(r, "a") for r in used]
        answer = f"total_{ka}={sum(r['a'] for r in used)}"
    def bid(record, kind):
        return next(b["id"] for b in record["blocks"] if b["id"].endswith("-"+kind))
    fact_ids = sorted(bid(record, kind) for record, kind in facts)
    decision_ids = [bid(first, "scope")] if task_type == "conditional" else []
    identities = [] if task_type == "conditional" else sorted(r["source"] for r in used)
    headers = [bid(r, "header") for r in used] if identities else []
    constraints = [{"source": first["source"],
                    "attributes": dict(zip(spec["attribute_keys"], first["attributes"]))}]
    if task_type != "conditional":
        constraints = []
    blocks = [b for r in records for b in r["blocks"]]
    sources = [{k:r[k] for k in ("source", "version", "text")} for r in records]
    random.Random(20261110000 + index*100 + seed).shuffle(blocks)
    random.Random(20261111000 + index*100 + seed).shuffle(sources)
    return {
        "id": f"frontier-{domain}-{task_type}-s{seed:02d}", "schema": SCHEMA,
        "seed": seed, "budget": BUDGET,
        "factors": {"domain": domain, "task_type": task_type},
        "question": question, "blocks": blocks, "sources": sources,
        "evaluator": {
            "fact_ids": fact_ids, "decision_ids": decision_ids,
            "identity_sources": identities,
            "required_ids": sorted(fact_ids+decision_ids+headers), "answer": answer,
            "query_target_sources": [r["source"] for r in used],
            "descriptor_constraints": constraints,
            "condition": condition,
            "source_block_counts": {r["source"]:r["block_count"] for r in records},
            "coverage_note": (
                "Public identity/alias mapping may be supplied by a common "
                "navigation directory. Applicability and the mode threshold "
                "require the scope decision block; identity-only navigation "
                "does not replace it. Coverage is not measured model accuracy."
            ),
        },
    }


def build_cases() -> list[dict]:
    """All 24 fixed domain/task-type/seed cases, without outcome filtering."""
    return [make_case(domain, task_type, seed)
            for domain, task_type, seed in itertools.product(DOMAINS, TASK_TYPES, SEEDS)]


def fixed_live_case_ids() -> list[str]:
    """All 24 cases across both seeds; no screening-based choice."""
    return [c["id"] for c in build_cases()]
