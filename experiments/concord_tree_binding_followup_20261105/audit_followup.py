"""Independent read-only audit of the frozen offline follow-up cohorts.

It verifies saved artifacts and raw-resource versions, independently recounts
evidence coverage/bytes, and replays selectors only when their actual imported
source files match the frozen hashes. No model call or source repair occurs.
The output is exclusive; existing audit results are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "runs/concord-tree-binding-followup-20261105"
COHORTS = ("development-v2", "structural-v1")
PREVIOUS = ROOT / "runs/concord-tree-conditional-aggregate-20261105-v1"


def read(path):
    return json.loads(path.read_text())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Checks:
    def __init__(self):
        self.counts = Counter()

    def require(self, condition, category, detail):
        self.counts[category] += 1
        if not condition:
            raise AssertionError(f"{category}: {detail}")


def independent_navigation(parts, stock, check):
    titles, aliases, paths = {}, {}, set()
    for entries in parts.values():
        for part in entries:
            if part["scope"] is None:
                continue
            source = part["scope"]["sources"][0][0]
            paths.add(source)
            for line in part["text"].splitlines():
                if line.startswith("Title:"):
                    value = line[len("Title:"):].strip()
                    check.require(source not in titles or titles[source] == value, "navigation", "inconsistent title")
                    titles[source] = value
                elif line.startswith("Aliases:"):
                    value = "; ".join(v.strip() for v in line[len("Aliases:"):].strip().split(";") if v.strip())
                    check.require(source not in aliases or aliases[source] == value, "navigation", "inconsistent aliases")
                    aliases[source] = value
    check.require(set(titles) == paths == set(aliases), "navigation", "missing public identity metadata")
    old = "Available current sources:\n" + "\n".join(sorted(paths))
    newest = max(i for i, message in enumerate(stock) if message["role"] == "tool")
    check.require(stock[newest]["content"] == old, "navigation", "inventory not current")
    content = "Available current sources:\n" + "\n".join(
        f"{source} | Title: {titles[source]} | Aliases: {aliases[source]}" for source in sorted(paths))
    return newest, content, len(content.encode()) - len(old.encode())


def verify_official(check, expected):
    manifest_path = ROOT / "reproductions/concord-migration-contract-20261013/source-manifest.json"
    upstream = ROOT / "reproductions/concord-migration-contract-20261013/upstream"
    manifest = read(manifest_path)
    check.require(digest(manifest_path) == expected["manifest_sha256"], "official", "manifest hash")
    check.require(manifest["commit"] == expected["commit"], "official", "commit")
    for name, item in manifest["files"].items():
        check.require(digest(upstream / name) == item["sha256"], "official", name)
    check.require(len(manifest["files"]) == expected["verified_files"], "official", "file count")
    return len(manifest["files"])


def audit_cohort(name, project, imported_files):
    folder = RUN_ROOT / name
    check = Checks()
    artifact_names = ("protocol.json", "fixtures.json", "prepared.json", "rows.json", "summary.json")
    hashes = {file: digest(folder / file) for file in artifact_names}
    protocol = read(folder / "protocol.json")
    fixtures = read(folder / "fixtures.json")
    prepared = read(folder / "prepared.json")
    rows = read(folder / "rows.json")
    saved_summary = read(folder / "summary.json")
    check.require(hashes["fixtures.json"] == protocol["fixtures_sha256"], "frozen", "fixture hash")
    drift = []
    for filename, expected in protocol["source_hashes"].items():
        check.require(digest(folder / "code_snapshot" / filename) == expected, "snapshot", filename)
        if digest(ROOT / filename) != expected:
            drift.append(filename)
    selector_imports = sorted(filename for filename in imported_files if filename in protocol["source_hashes"])
    for filename in selector_imports:
        check.require(digest(ROOT / filename) == protocol["source_hashes"][filename], "selector_source", filename)
    check.require(not set(drift) & set(selector_imports), "selector_source", "imported source drift")
    official_count = verify_official(check, protocol["official"])
    fixture_by_id = {case["id"]: case for case in fixtures}
    check.require(len(fixture_by_id) == len(fixtures), "design", "duplicate fixture IDs")
    expected_cases = 12 if protocol["scope"] == "development" else 108
    check.require(len(fixtures) == expected_cases, "design", "cohort size")
    expected_records = {(case_id, budget) for case_id in fixture_by_id for budget in protocol["budgets"]}
    check.require(len(prepared) == len(expected_records), "design", "prepared count")
    observed_records = {(record["case"]["id"], record["budget"]) for record in prepared}
    check.require(observed_records == expected_records, "design", "missing or extra prepared cases")
    row_by_key = {(row["case"], row["budget"], row["mode"]): row for row in rows}
    expected_rows = {(case_id, budget, mode) for case_id, budget in expected_records for mode in protocol["modes"]}
    check.require(set(row_by_key) == expected_rows and len(row_by_key) == len(rows), "design", "row coverage/duplicates")
    if protocol["scope"] == "development":
        old = {case["id"]: case for case in read(PREVIOUS / "prepared.json")}
        originals = {case["id"]: case for case in read(PREVIOUS / "fixtures.json")}
        for case in fixtures:
            check.require(case == originals[case["id"]], "development_identity", "fixture changed")
    else:
        old = None
    summaries = defaultdict(list)
    runtime_hashes = {}
    fixture_version_differences = set()
    common_inputs = {}
    replay_count = 0
    for record in prepared:
        case = record["case"]
        case_id, budget = case["id"], record["budget"]
        check.require(case == fixture_by_id[case_id], "fixture_identity", case_id)
        check.require(set(record["modes"]) == set(protocol["modes"]), "design", "prepared modes")
        stock, parts = record["stock"], {int(i): entries for i, entries in record["parts"].items()}
        positions = {tuple(entry["position"]): entry["id"] for entry in record["positions"]}
        block_by_id = {block["id"]: block for block in case["blocks"]}
        check.require(len(block_by_id) == len(case["blocks"]), "fixture_identity", "duplicate block IDs")
        check.require(set(positions.values()) == set(block_by_id), "raw_evidence", "position map missing/extra blocks")
        check.require(len(positions) == len(block_by_id), "raw_evidence", "position aliases")
        public_input = canonical([stock, parts])
        if case_id in common_inputs:
            check.require(common_inputs[case_id] == text_digest(public_input.decode()), "common_input", "budgets changed source input")
        common_inputs[case_id] = text_digest(public_input.decode())
        check.require([message["content"] for message in stock if message["role"] == "user"] == [case["question"]],
                      "common_input", "question differs or contains extra user data")
        if old is not None:
            check.require(stock == old[case_id]["modes"]["stock"]["messages"], "development_identity", "history changed")
            check.require(parts == {int(i): entries for i, entries in old[case_id]["observation_parts"].items()},
                          "development_identity", "backing observations changed")
        reconstructed_sources = defaultdict(str)
        for block in case["blocks"]:
            reconstructed_sources[block["source"]] += block["text"].rstrip("\n") + "\n"
        check.require(dict(reconstructed_sources) == record["sources"], "resource", "installed source construction")
        workspace = (PREVIOUS / "workspaces" / case_id) if old is not None else (folder / "workspaces" / case_id)
        for source, text in record["sources"].items():
            expected_version = text_digest(text)
            check.require(digest(workspace / source) == expected_version, "resource", "disk source differs")
            runtime_hashes[f"{case_id}/{source}"] = expected_version
        scoped_positions = set()
        for i, entries in parts.items():
            check.require("".join(part["text"] for part in entries) == stock[i]["content"], "raw_evidence", "parts do not form original observation")
            for j, part in enumerate(entries):
                if part["scope"] is None:
                    continue
                scoped_positions.add((i, j))
                check.require((i, j) in positions, "raw_evidence", "unmapped source observation")
                block = block_by_id[positions[i, j]]
                check.require(part["text"] in (block["text"].rstrip("\n"), block["text"].rstrip("\n") + "\n"),
                              "raw_evidence", "observation is not its unchanged fixture text")
                bound = part["scope"]["sources"]
                check.require(len(bound) == 1 and bound[0][0] == block["source"], "provenance", "source association")
                check.require(bound[0][1] == text_digest(record["sources"][bound[0][0]]), "provenance", "runtime version differs from current resource")
                if block["version"] != bound[0][1]:
                    fixture_version_differences.add((case_id, block["source"]))
        check.require(scoped_positions == set(positions), "raw_evidence", "position map is not exactly the scoped observations")
        inventory, directory, nav_bytes = independent_navigation(parts, stock, check)
        ev = case["evaluator"]
        required = set(ev["evidence_ids"] if "evidence_ids" in ev else ev["fact_ids"] + ev["decision_ids"])
        check.require(required <= set(block_by_id), "coverage", "required label refers to absent block")
        for mode in protocol["modes"]:
            # No labels/factors are accepted by this public selector call.
            # Any unexpected file or network access during it fails the audit.
            with patch("builtins.open", side_effect=AssertionError("Selector file read")), \
                    patch("pathlib.Path.open", side_effect=AssertionError("Selector path read")), \
                    patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("Selector network request")):
                sent, stats = project(stock, parts, mode, budget)
            replay_count += 1
            check.require(canonical([stock, parts]) == public_input, "common_input", "selector mutated common input")
            stored = record["modes"][mode]["statistics"]
            check.require(canonical(stats) == canonical(stored), "selector_replay", f"{case_id}/{budget}/{mode}")
            kept_positions = list(map(tuple, stored["kept_positions"]))
            kept = set(kept_positions)
            check.require(len(kept) == len(kept_positions) and kept <= set(positions), "coverage", "duplicate/unbound kept position")
            omitted = set(positions) - kept
            check.require(set(map(tuple, stored["omitted_positions"])) == omitted, "coverage", "omission complement")
            expected_body = sum(len(parts[i][j]["text"].encode()) for i, j in kept)
            expected_charge = expected_body + (0 if mode == "stock" else nav_bytes)
            check.require(stored["old_kept_bytes"] == expected_body, "budget", "raw bytes differ")
            check.require(stored["charged_bytes"] == expected_charge, "budget", "navigation or raw bytes uncharged")
            if mode != "stock":
                check.require(expected_charge <= budget, "budget", "limited arm exceeds shared budget")
                check.require(sent[inventory]["content"] == directory, "navigation", "projected directory differs")
            else:
                check.require(not omitted, "coverage", "full-context control omitted evidence")
            for i, (before, after) in enumerate(zip(stock, sent)):
                check.require({k: v for k, v in before.items() if k != "content"} ==
                              {k: v for k, v in after.items() if k != "content"}, "message_protocol", "role or tool ID changed")
                if before["role"] in ("assistant", "user"):
                    check.require(after == before, "message_protocol", "query/assistant content changed")
                elif before["role"] == "tool" and i != inventory:
                    hidden = [part for j, part in enumerate(parts[i]) if (i, j) in omitted]
                    if hidden:
                        missing_sources = sorted({source for part in hidden for source, _ in part["scope"]["sources"]})
                        expected = "".join(part["text"] for j, part in enumerate(parts[i]) if (i, j) not in omitted)
                        expected += "\n[Not loaded from: " + "; ".join(missing_sources) + "]\n"
                    else:
                        expected = before["content"]
                    check.require(after["content"] == expected, "rendered_evidence", "tool text changed beyond selection/omission notice")
            kept_ids = {positions[position] for position in kept}
            expected_row = {"case": case_id, "cohort": protocol["scope"], "budget": budget, "mode": mode,
                            "factors": case["factors"], "all_required": required <= kept_ids,
                            "required_count": len(required), "required_kept": len(required & kept_ids),
                            "kept_ids": sorted(kept_ids), "missing_ids": sorted(required - kept_ids),
                            "body_bytes": expected_body, "charged_bytes": expected_charge}
            row = row_by_key[case_id, budget, mode]
            check.require({k: v for k, v in row.items() if k != "elapsed_seconds"} == expected_row,
                          "row_recount", f"{case_id}/{budget}/{mode}")
            check.require(isinstance(row["elapsed_seconds"], (int, float)) and row["elapsed_seconds"] >= 0,
                          "timing", "invalid saved duration")
            summaries[budget, mode].append(expected_row)
    expected_summary = {"scope": protocol["scope"], "base_cases": len(fixtures), "rows": len(rows), "provider_requests": 0,
                        "groups": [{"budget": budget, "mode": mode, "n": len(group),
                                    "all_required": sum(row["all_required"] for row in group),
                                    "required_kept": sum(row["required_kept"] for row in group),
                                    "required_count": sum(row["required_count"] for row in group)}
                                   for (budget, mode), group in sorted(summaries.items())]}
    check.require(saved_summary == expected_summary, "summary_recount", name)
    for filename, before in hashes.items():
        check.require(digest(folder / filename) == before, "read_only", filename)
    for key, version in runtime_hashes.items():
        case_id, source = key.split("/corpus/", 1)
        workspace = (PREVIOUS / "workspaces" / case_id) if old is not None else (folder / "workspaces" / case_id)
        check.require(digest(workspace / "corpus" / source) == version, "read_only", "resource changed during audit")
    return {"cohort": name, "status": "passed", "checks": dict(sorted(check.counts.items())),
            "checks_total": sum(check.counts.values()), "artifact_sha256": hashes,
            "snapshot_files_verified": len(protocol["source_hashes"]), "official_files_verified": official_count,
            "selector_replays": replay_count, "selector_imported_files_verified": selector_imports,
            "current_nonselector_source_drift": drift,
            "current_source_drift_note": "Snapshot hashes remain intact. Listed current files are not imported by selector replay; development fixtures were reused unchanged.",
            "resource_versions_verified": len(runtime_hashes),
            "fixture_vs_runtime_version_differences": len(fixture_version_differences),
            "version_note": "Fixture source text is ordered before observation shuffling. Runtime resources are rebuilt in shuffled observation order, so runtime SHA is checked against actual installed bytes, not the preconstruction fixture version.",
            "summary": expected_summary,
            "limitations": "Coverage is independently recounted relative to the frozen evidence labels; this does not measure model accuracy, token savings, semantic completeness outside those labels, or independent task count across paired variants."}


def main(output):
    if output.exists():
        raise FileExistsError(f"Audit output already exists: {output}")
    # Import before collecting the dependency closure. These imports do not
    # invoke any selector or model; the recorded/current hashes are checked
    # before the first replay in each cohort.
    from .projection import project
    imported = set()
    for module in tuple(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file is None:
            continue
        path = Path(file).resolve()
        try:
            relative = str(path.relative_to(ROOT))
        except ValueError:
            continue
        if path.suffix == ".py":
            imported.add(relative)
    cohorts = [audit_cohort(name, project, imported) for name in COHORTS]
    result = {"status": "passed", "provider_requests": 0, "read_only_audit": True,
              "audit_source_sha256": digest(Path(__file__)), "cohorts": cohorts,
              "checks_total": sum(cohort["checks_total"] for cohort in cohorts),
              "selector_replays": sum(cohort["selector_replays"] for cohort in cohorts)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"status": result["status"], "checks": result["checks_total"],
                      "selector_replays": result["selector_replays"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN_ROOT / "audit-offline.json")
    main(parser.parse_args().output)
