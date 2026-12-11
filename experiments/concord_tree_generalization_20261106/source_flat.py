"""Source-aware evidence selection using flat rows and inverted postings.

This is a deliberately strong ablation: it preserves the previous routed
policy's public matching, dependency components, witness retention, ordering
and byte accounting without constructing or traversing a tree. It never
calls the routed selector. Source aggregation is available to a flat index.

Inputs are public messages, observation text/provenance and a byte budget.
There is no evaluator, answer label, task family or hidden-source argument.
"""
from collections import defaultdict
import math

from experiments.concord_demand.projection import STOP_WORDS, candidate_blocks
from experiments.concord_tree_binding_20261105.projection import body, public_components
from experiments.concord_tree_binding_followup_20261105.projection import query_items, words
from experiments.concord_tree_identity_20261105.projection import (
    _render, identity_matches, normalize, source_navigation,
)


MODE = "flat_source_bundle"


def _query_terms(item, identities):
    tokens = normalize(item)
    occupied = {position for entries in identities.values() for entry in entries
                for position in range(*entry["query_token_span"])}
    return {token for position, token in enumerate(tokens)
            if position not in occupied and token not in STOP_WORDS and not token.isdecimal()}


def project(stock, parts, mode=MODE, budget=2400):
    if mode != MODE:
        raise ValueError("Unknown flat-source arm")
    if type(budget) is not int or budget < 0:
        raise ValueError("Invalid evidence budget")
    directory = source_navigation(stock, parts)
    allowance = budget - directory["extra_bytes"]
    if allowance < 0:
        raise ValueError("Navigation exceeds evidence budget")
    candidates, _ = candidate_blocks(stock, parts)
    question = "\n".join(message["content"] for message in stock if message["role"] == "user")
    items, remainder = query_items(question)
    components, edges = public_components(candidates)

    # One row per indivisible public-text component. A posting is an ordinary
    # list of row numbers with the same provenance key, not a parent node.
    rows, source_postings = [], defaultdict(list)
    for row_id, indices in enumerate(components):
        provenance = {candidates[index]["branch"] for index in indices}
        if len(provenance) != 1:
            raise ValueError("Cross-source component")
        source_key = next(iter(provenance))
        source = candidates[indices[0]]["scope"]["sources"][0][0]
        terms = set().union(*(words(body(candidates[index]["text"])) for index in indices))
        row = {"row_id": row_id, "source_key": source_key, "source": source,
               "positions": [list(candidates[index]["position"]) for index in indices],
               "terms": terms, "bytes": sum(candidates[index]["bytes"] for index in indices)}
        rows.append(row)
        source_postings[source_key].append(row_id)

    source_vocabularies = {source_key: set().union(*(rows[row_id]["terms"] for row_id in posting))
                           for source_key, posting in source_postings.items()}
    term_source_postings = defaultdict(set)
    for source_key, vocabulary in source_vocabularies.items():
        for term in vocabulary:
            term_source_postings[term].add(source_key)
    source_count = len(source_postings)
    weights = {term: math.log(1 + (source_count - len(posting) + .5) / (len(posting) + .5))
               for term, posting in term_source_postings.items()}
    instruction_terms = words(remainder)
    identities = [identity_matches(item, directory, include_aliases=True) for item in items]
    queries = [_query_terms(item, found) for item, found in zip(items, identities)]
    descriptors = [{term for term in query if 0 < len(term_source_postings.get(term, ())) < source_count}
                   for query in queries]

    def relevance(query, vocabulary):
        return sum(weights[term] for term in query & vocabulary)

    requests = []
    for item_index, query in enumerate(queries):
        offers = []
        descriptor = descriptors[item_index]
        # Scan the flat rows. A row obtains its source aggregate through a
        # keyed posting lookup; no hierarchical walk or parent score exists.
        for row in rows:
            source = row["source"]
            exact_identity = int(source in identities[item_index])
            if identities[item_index] and not exact_identity:
                continue
            source_key = row["source_key"]
            route = relevance(descriptor, source_vocabularies[source_key])
            bundle = {row["row_id"]}
            missing = (descriptor & source_vocabularies[source_key]) - row["terms"]
            while missing:
                witnesses = [row_id for row_id in source_postings[source_key]
                             if row_id not in bundle and missing & rows[row_id]["terms"]]
                if not witnesses:
                    raise AssertionError("Public route witness is missing")
                witness = min(witnesses, key=lambda row_id: (
                    -relevance(missing, rows[row_id]["terms"]) / rows[row_id]["bytes"],
                    rows[row_id]["bytes"], row_id))
                bundle.add(witness)
                missing -= rows[witness]["terms"]
            local = relevance(query | instruction_terms, row["terms"])
            if local <= 0:
                continue
            members = tuple(sorted(bundle))
            total_cost = sum(rows[row_id]["bytes"] for row_id in bundle)
            offers.append({"members": members, "source": source, "route": route, "local": local,
                           "rank": (-exact_identity, -route, -local, total_cost, members)})
        requests.append(sorted(offers, key=lambda offer: offer["rank"]))

    selected_rows, trace, served = set(), [], []
    used = 0
    for item_index, offers in enumerate(requests):
        selected_offer = None
        for offer in offers:
            added = set(offer["members"]) - selected_rows
            additional_bytes = sum(rows[row_id]["bytes"] for row_id in added)
            if additional_bytes <= allowance - used:
                selected_offer = (offer, added, additional_bytes)
                break
        if selected_offer is None:
            served.append(False)
            trace.append({"item": item_index + 1, "status": "no_affordable_public_match"})
            continue
        offer, added, additional_bytes = selected_offer
        selected_rows.update(added)
        used += additional_bytes
        served.append(True)
        trace.append({"item": item_index + 1, "status": "selected", "source": offer["source"],
                      "components": list(offer["members"]), "incremental_bytes": additional_bytes,
                      "used_bytes": used, "route_score": offer["route"], "local_score": offer["local"]})
    selected_candidates = [index for row_id in sorted(selected_rows) for index in components[row_id]]
    messages, stats = _render(stock, parts, candidates, selected_candidates, allowance)
    messages[directory["inventory_index"]]["content"] = directory["content"]
    if stats["old_kept_bytes"] != used or used + directory["extra_bytes"] > budget:
        raise AssertionError("Flat-source budget mismatch")
    stats.update({"method": MODE, "navigation": directory, "navigation_bytes": directory["extra_bytes"],
                  "body_budget": allowance, "shared_budget": budget, "charged_bytes": used + directory["extra_bytes"],
                  "dependency_edges": edges, "components": [row["positions"] for row in rows],
                  "query_items": items, "discriminative_terms": [sorted(query) for query in descriptors],
                  "item_trace": trace, "has_public_candidate": served,
                  "policy": "Flat component rows with source and term postings; identical per-item source aggregation, witness retention, ranking, and sequential budget policy.",
                  "representation": "flat rows plus source/term postings; no tree construction or traversal",
                  "numeric_terms_used_for_retrieval": False, "source_updates_tested": False})
    return messages, stats
