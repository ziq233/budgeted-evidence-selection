"""Offline, denominator-preserving ARE body compatibility and mutation audit.

No model, evaluator, future event, filesystem app, or whole environment is used.
This independently serializes native outputs; core serialization is not its oracle.
Run in the pinned ARE venv with PYTHONHASHSEED=0. Output directories must be new.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime
import enum
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
SEED = "AgentIP-ARE-read-contract-mutations-20261026-v1"
ABSENT = "__agentip_read_contract_absent_20261026__"
APP_NAMES = {"Contacts", "Calendar", "Shopping"}
EXPECTED_READ_COUNTS = {"Contacts": 4, "Calendar": 6, "Shopping": 7}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def oracle_tree(value):
    """Independent type/order-sensitive native representation, including dates.

    Does not import or call any read-contract serializer. Dict order and tuple/list
    distinctions matter. Dataclass fields are declared data, not dynamic properties.
    """
    cls = type(value)
    label = cls.__module__ + "." + cls.__qualname__
    if value is None or cls in (bool, int, str):
        return {"type": label, "value": value}
    if cls is float:
        return {"type": label, "value": repr(value)}
    if cls is bytes:
        return {"type": label, "value": value.hex()}
    if isinstance(value, enum.Enum):
        return {"type": label, "member": value.name, "value": oracle_tree(value.value)}
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return {"type": label, "value": value.isoformat()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"type": label, "fields": [[f.name, oracle_tree(getattr(value, f.name))] for f in dataclasses.fields(value)]}
    if cls is dict:
        return {"type": label, "items": [[oracle_tree(k), oracle_tree(v)] for k, v in value.items()]}
    if cls in (list, tuple):
        return {"type": label, "items": [oracle_tree(v) for v in value]}
    raise TypeError("Independent native serializer does not support " + label)


def native_wire(value):
    return json.dumps(oracle_tree(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def at(state, path):
    for kind, key in path:
        state = getattr(state, key) if kind == "field" else state[key]
    return state


def assign(state, path, value):
    parent = at(state, path[:-1])
    kind, key = path[-1]
    if kind == "field":
        setattr(parent, key, value)
    else:
        parent[key] = value


def path_key(path):
    return json.dumps(path, ensure_ascii=False, separators=(",", ":"))


def scalar_replacement(value):
    if type(value) is bool:
        return not value
    if isinstance(value, enum.Enum):
        others = [m for m in type(value) if m != value]
        return others[0] if others else value
    if type(value) is str:
        return value + " [read-contract audit]"
    if type(value) is int:
        return value - 1 if value >= 100 else value + 1
    if type(value) is float:
        return value + 0.125
    return value


def mutation_inventory(state, limit):
    scalar, structural = [], []

    def walk(value, path):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                # IDs retain identity; computed date labels retain consistency.
                if field.name.endswith("_id") or field.name in {"name"} and not path:
                    continue
                if field.name in {"start_strftime", "end_strftime"}:
                    continue
                walk(getattr(value, field.name), path + (("field", field.name),))
        elif type(value) in (dict, list):
            if value:
                structural.extend({"kind": kind, "path": path} for kind in ("delete_first", "append_copy"))
            if len(value) > 1:
                structural.append({"kind": "reverse_order", "path": path})
            for key, child in (value.items() if type(value) is dict else enumerate(value)):
                walk(child, path + (("key" if type(value) is dict else "index", key),))
        elif path and scalar_replacement(value) != value:
            scalar.append({"kind": "scalar_field", "path": path})

    walk(state, ())
    rank = lambda record: digest((SEED + "\n" + record["kind"] + "\n" + path_key(record["path"])).encode())
    # Top-level relation operations are always present; remaining cases are hash
    # selected before seeing any native output or guard. Every selected mutation
    # is applied to every successfully captured query of this app.
    top = [record for record in structural if len(record["path"]) == 1]
    nested = [record for record in structural if len(record["path"]) != 1]
    selected = [{"kind": "no_change", "path": ()}] + sorted(scalar, key=rank)[:limit] + top + sorted(nested, key=rank)[:limit]
    return selected, {"scalar_candidates": len(scalar), "structural_candidates": len(structural), "selected": len(selected), "scalar_limit": limit, "nested_structural_limit": limit}


def apply_mutation(original, record):
    state = copy.deepcopy(original)  # One memory-only app; never an Env or Files app.
    kind, path = record["kind"], record["path"]
    if kind == "no_change":
        return state
    target = at(state, path)
    if kind == "scalar_field":
        assign(state, path, scalar_replacement(target))
        # Calendar native objects store these display labels alongside timestamps.
        # Recompute only the derived field to preserve the dataclass invariant.
        if path[-1] in (("field", "start_datetime"), ("field", "end_datetime")):
            event = at(state, path[:-1])
            event.__post_init__()
        return state
    if type(target) is dict:
        keys = list(target)
        if kind == "delete_first":
            del target[keys[0]]
        elif kind == "reverse_order":
            assign(state, path, dict(reversed(list(target.items()))))
        elif kind == "append_copy":
            key = ABSENT
            assert key not in target
            value = copy.deepcopy(target[keys[0]])
            if dataclasses.is_dataclass(value):
                for field in dataclasses.fields(value):
                    if field.name.endswith("_id") and getattr(value, field.name) == keys[0]:
                        setattr(value, field.name, key)
            target[key] = value
    elif type(target) is list:
        if kind == "delete_first":
            del target[0]
        elif kind == "reverse_order":
            target.reverse()
        elif kind == "append_copy":
            target.append(copy.deepcopy(target[0]))
    else:
        raise AssertionError("Invalid structural mutation")
    return state


def variants(name, app):
    simple = {
        "get_contacts": [{}, {"offset": 1}],
        "get_current_user_details": [{}],
        "search_contacts": [{"query": "a"}, {"query": ABSENT}],
        "get_calendar_events_from_to": [
            {"start_datetime": "2000-01-01 00:00:00", "end_datetime": "2100-01-01 00:00:00"},
            {"start_datetime": "2000-01-01 00:00:00", "end_datetime": "2100-01-01 00:00:00", "offset": 1, "limit": 1},
        ],
        "read_today_calendar_events": [{}], "get_all_tags": [{}],
        "search_events": [{"query": "a"}, {"query": ABSENT}],
        "list_all_products": [{}, {"offset": 1, "limit": 1}],
        "search_product": [{"product_name": "a"}, {"product_name": ABSENT}],
        "list_cart": [{}], "list_orders": [{}],
    }
    if name in simple:
        return simple[name]
    id_fields = {
        "get_contact": ("contacts", "contact_id"),
        "get_calendar_event": ("events", "event_id"),
        "get_product_details": ("products", "product_id"),
        "get_order_details": ("orders", "order_id"),
    }
    if name in id_fields:
        relation, param = id_fields[name]
        keys = sorted(getattr(app, relation))
        values = ([keys[0], keys[-1]] if keys else []) + [ABSENT]
        return [{param: value} for value in dict.fromkeys(values)]
    if name == "get_calendar_events_by_tag":
        tags = sorted({event.tag for event in app.events.values() if event.tag})
        return [{"tag": tag} for tag in ([tags[0]] if tags else []) + [ABSENT, ""]]
    if name == "get_discount_code_info":
        codes = sorted({code for per_item in app.discount_codes.values() for code in per_item})
        return [{}] + ([{"discount_code": codes[0]}] if codes else []) + [{"discount_code": ABSENT}]
    raise AssertionError("No argument protocol for discovered READ method " + name)


def run(args):
    audit_started = time.perf_counter()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    tmp = out / "tmp"
    tmp.mkdir()
    os.environ.update({"TMPDIR": str(tmp), "HF_HOME": str(out / "hf-cache"), "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    tempfile.tempdir = str(tmp)
    import dotenv
    dotenv.load_dotenv = lambda *a, **kw: False
    network_attempts = []

    def no_network(*a, **kw):
        network_attempts.append("blocked network call")
        raise RuntimeError("This probe forbids all network/model calls")

    socket.socket.connect = no_network
    socket.create_connection = no_network
    from are.simulation.data_handler.models import ExportedApp
    from are.simulation.scenarios.scenario_imported_from_json.scenario import get_apps
    from are.simulation.time_manager import TimeManager
    from are.simulation.tool_utils import OperationType
    from are.simulation.types import EventRegisterer
    from experiments.concord_read_contract import core

    manifest_path = ROOT / "runs/are-preflight-20261026/selected-files.json"
    manifest = json.loads(manifest_path.read_text())
    runtime_files = [Path(__file__), Path(core.__file__), manifest_path]
    runtime_files.extend(sorted((ROOT / "reproductions/are-20261026/upstream/are").rglob("*.py")))
    runtime_files.extend(Path(record["path"]) for record in manifest["records"])
    source_hashes = {str(path): digest(path.read_bytes()) for path in runtime_files}
    snapshot_sources = {path for path in runtime_files if path.suffix == ".py"}
    snapshot_sources.update(Path(__file__).parent.glob("test*.py"))
    snapshot_sources.add(Path(__file__).parent / "__init__.py")
    source_snapshot_manifest = []
    for path in sorted(snapshot_sources):
        payload = path.read_bytes()
        relative = path.relative_to(ROOT)
        destination = out / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(payload)
        source_snapshot_manifest.append({"original": str(path), "snapshot": str(destination.relative_to(out)), "sha256": digest(payload), "runtime_hash_checked_at_end": str(path) in source_hashes})
    write_json(out / "source-snapshot-manifest.json", source_snapshot_manifest)
    protocol = {
        "source_hashes": source_hashes, "python": sys.version, "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "model_calls": 0, "tokens": 0, "scope": "Unmodified original unwrapped READ bodies, only initial Contacts/Calendar/Shopping app state; not wrapper/logging equivalence or a live model benchmark",
        "expected_read_methods": EXPECTED_READ_COUNTS, "frozen_selection_manifest": str(manifest_path),
        "parameters": "Defaults; offset=1/limit=1; fixed query a or fixed absent marker; first/last current public ID and absent ID; first public tag/code and absent marker; fixed 2000-2100 calendar range",
        "mutation_seed": SEED, "per_app_scalar_and_nested_structure_limits": args.mutation_limit,
        "mutation_selection": "Hash-ranked paths, independent of native output and guards; all top-level relation operations and no-change control included; each is checked against every captured call",
        "mutation_caveat": "Local schema-shaped state perturbations, not benchmark event trajectories; copied memberships may not preserve all cross-record business invariants. Calendar timestamp perturbations also update derived display fields.",
        "hidden_fields_used": [], "scenario_fields_read": ["apps filtered by fixed app names", "metadata.definition.start_time for frozen native clock"],
    }
    write_json(out / "protocol.json", protocol)
    counts = Counter()
    timing = Counter()
    inventory, captures, mutations, failures, scope_context = [], [], [], [], []
    app_state_hashes = {name: [] for name in APP_NAMES}
    start = time.perf_counter()
    with (out / "mutation-checks.jsonl").open("x") as check_stream:
        for record in manifest["records"]:
            raw = Path(record["path"]).read_bytes()
            assert digest(raw) == record["sha256"]
            scenario = json.loads(raw)
            memory_exports = [entry for entry in scenario["apps"] if entry["class_name"] not in {"SandboxLocalFileSystem", "VirtualFileSystem", "AgentUserInterface"}]
            memory_apps = get_apps([ExportedApp(**entry) for entry in memory_exports])
            assert {app.name for app in memory_apps} == {entry["name"] for entry in memory_exports}, "Official app loader omitted an app"
            apps = [app for app in memory_apps if app.name in APP_NAMES]
            assert {app.name for app in apps} == APP_NAMES
            for memory_app in memory_apps:
                read_names, unknown_names = [], []
                for tool in memory_app.get_tools():
                    operation = getattr(tool.function, "__operation_type__", None)
                    if tool.write_operation is False and operation == OperationType.READ:
                        read_names.append(tool.name)
                    elif tool.write_operation is None or operation is None:
                        unknown_names.append(tool.name)
                scope_context.append({"scenario": record["id"], "app": memory_app.name, "declared_read_count": len(read_names), "declared_read_tools": sorted(read_names), "unclassified_tools": sorted(unknown_names), "body_probed": memory_app.name in APP_NAMES})
            clock = TimeManager()
            clock.reset(scenario["metadata"]["definition"]["start_time"])
            clock.pause()
            for app in sorted(apps, key=lambda app: app.name):
                app.register_time_manager(clock)
                original_state = native_wire(app)
                app_state_hashes[app.name].append(digest(original_state))
                candidates, mutation_counts = mutation_inventory(app, args.mutation_limit)
                mutation_entry = {"scenario": record["id"], "app": app.name, **mutation_counts, "cases": candidates}
                mutations.append(mutation_entry)
                contracts = []
                reads = 0
                for tool in sorted(app.get_tools(), key=lambda tool: tool.name):
                    declared = getattr(tool.function, "__operation_type__", None)
                    is_read = tool.write_operation is False and declared == OperationType.READ
                    formatter = getattr(tool.function, "llm_formatter", None)
                    inv = {"scenario": record["id"], "app": app.name, "tool": tool.name, "write_operation": tool.write_operation, "declared_operation": str(declared), "included_read": is_read, "has_llm_formatter": formatter is not None, "formatter_name": getattr(formatter, "__qualname__", None)}
                    inventory.append(inv)
                    if not is_read:
                        continue
                    reads += 1
                    counts["read_method_scenario_pairs"] += 1
                    fn = inspect.unwrap(tool.function)
                    for variant_index, kwargs in enumerate(variants(fn.__name__, app)):
                        counts["argument_cases"] += 1
                        case_id = f"{record['id']}/{tool.name}/{variant_index}"
                        item = {"case_id": case_id, "scenario": record["id"], "app": app.name, "method": fn.__name__, "arguments": kwargs, "intentional_absent_argument": ABSENT in kwargs.values(), "intentional_empty_tag": fn.__name__ == "get_calendar_events_by_tag" and kwargs.get("tag") == "", "source_file": inspect.getsourcefile(fn), "source_line": inspect.getsourcelines(fn)[1]}
                        tick = time.perf_counter()
                        try:
                            with EventRegisterer.disable():
                                value = fn(app, **kwargs)
                        except Exception as error:
                            timing["native_capture_seconds"] += time.perf_counter() - tick
                            item.update(native_status="error", native_error_type=type(error).__name__, native_error=str(error))
                            counts["native_errors"] += 1
                            captures.append(item)
                            continue
                        timing["native_capture_seconds"] += time.perf_counter() - tick
                        tick = time.perf_counter()
                        wire = native_wire(value)
                        timing["native_capture_oracle_serialization_seconds"] += time.perf_counter() - tick
                        item.update(native_status="success", native_output_sha256=digest(wire), native_output_bytes=len(wire))
                        counts["native_successes"] += 1
                        tick = time.perf_counter()
                        try:
                            contract = core.capture(fn, app, **kwargs)
                        except Exception as error:
                            timing["capture_seconds"] += time.perf_counter() - tick
                            kind = "unsupported" if isinstance(error, core.UnsupportedError) else "capture_error"
                            item.update(capture_status=kind, capture_error_type=type(error).__name__, capture_error=str(error))
                            counts[kind] += 1
                            if kind == "capture_error":
                                failures.append({"kind": kind, "case_id": case_id, "error_type": type(error).__name__, "error": str(error)})
                            captures.append(item)
                            continue
                        timing["capture_seconds"] += time.perf_counter() - tick
                        native_equal = native_wire(contract.output) == wire
                        repr_equal = str(contract.output) == str(value)
                        item.update(capture_status="success", output_equal=native_equal, native_string_equal=repr_equal, guard_count=len(contract.guards), observations=contract.observations, reported_capture_seconds=contract.elapsed_seconds)
                        counts["captured_successes"] += 1
                        if not native_equal or not repr_equal:
                            failures.append({"kind": "capture_output_mismatch", "case_id": case_id})
                        contracts.append((case_id, fn, kwargs, contract, wire))
                        captures.append(item)
                assert reads == EXPECTED_READ_COUNTS[app.name], (app.name, reads)
                assert native_wire(app) == original_state, "Native/capture changed public dataclass state"
                for mutation_index, mutation in enumerate(candidates):
                    tick = time.perf_counter()
                    changed = apply_mutation(app, mutation)
                    timing["mutation_clone_setup_seconds"] += time.perf_counter() - tick
                    counts["mutated_app_states"] += 1
                    for case_id, fn, kwargs, contract, old_wire in contracts:
                        row = {"case_id": case_id, "mutation_index": mutation_index, "kind": mutation["kind"], "path": mutation["path"]}
                        counts["mutation_query_checks"] += 1
                        tick = time.perf_counter()
                        try:
                            result = core.validate(contract, changed, **kwargs)
                            row.update(validation_status="success", unchanged=result.unchanged, guards_checked=result.guards_checked, changed_guard_count=len(result.changed_guards))
                            counts["validation_stable" if result.unchanged else "validation_invalidated"] += 1
                        except Exception as error:
                            row.update(validation_status="error", error_type=type(error).__name__, error=str(error))
                            counts["validation_errors"] += 1
                        timing["validation_seconds"] += time.perf_counter() - tick
                        tick = time.perf_counter()
                        try:
                            with EventRegisterer.disable():
                                new_value = fn(changed, **kwargs)
                            new_wire = native_wire(new_value)
                            native_equal = new_wire == old_wire
                            row.update(native_status="success", native_equal=native_equal, native_sha256=digest(new_wire))
                        except Exception as error:
                            native_equal = False
                            row.update(native_status="error", native_equal=False, native_error_type=type(error).__name__, native_error=str(error))
                            counts["mutated_native_errors"] += 1
                        timing["mutation_native_and_oracle_seconds"] += time.perf_counter() - tick
                        if row.get("unchanged") is True:
                            if native_equal:
                                counts["stable_native_equal"] += 1
                            else:
                                failures.append({"kind": "false_stability", **row})
                        elif row.get("unchanged") is False and native_equal:
                            counts["conservative_invalidation_native_equal"] += 1
                        check_stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                assert native_wire(app) == original_state, "Mutation audits changed the original app"
    hashes_end = {str(path): digest(path.read_bytes()) for path in runtime_files}
    stable_sources = hashes_end == source_hashes
    if not stable_sources:
        failures.append({"kind": "source_changed_during_run", "changed_paths": [path for path in source_hashes if hashes_end[path] != source_hashes[path]]})
    if network_attempts:
        failures.append({"kind": "network_attempt", "count": len(network_attempts)})
    write_json(out / "inventory.json", inventory)
    write_json(out / "scope-context.json", scope_context)
    write_json(out / "captures.json", captures)
    write_json(out / "mutations.json", mutations)
    write_json(out / "failures.json", failures)
    per_app = {}
    for app_name in sorted(APP_NAMES):
        app_cases = [c for c in captures if c["app"] == app_name]
        supported = {c["method"] for c in app_cases if c.get("capture_status") == "success"}
        per_app[app_name] = {"declared_read_methods": EXPECTED_READ_COUNTS[app_name], "methods_with_at_least_one_supported_case": len(supported), "supported_methods": sorted(supported), "case_counts": dict(Counter(c.get("capture_status", "native_error") for c in app_cases))}
    full_context = {"memory_apps": sorted({row["app"] for row in scope_context}), "distinct_declared_read_tools": len({name for row in scope_context for name in row["declared_read_tools"]}), "declared_read_method_scenario_pairs": sum(row["declared_read_count"] for row in scope_context), "scope_selection": "Three-app development subset selected by feasible implementation/syntax; not representative random coverage of all GAIA2 tools", "initial_app_state_hashes": app_state_hashes, "distinct_initial_states_per_probed_app": {name: len(set(values)) for name, values in app_state_hashes.items()}}
    has_supported = counts["captured_successes"] > 0
    report = {"scope": protocol["scope"], "model_calls": 0, "tokens": 0, "network_attempts": len(network_attempts), "scenario_count": len(manifest["records"]), "distinct_read_methods": sum(EXPECTED_READ_COUNTS.values()), "full_memory_app_context": full_context, "counts": dict(counts), "per_app": per_app, "timings_seconds": dict(timing), "measurement_loop_seconds": time.perf_counter() - start, "wall_seconds": time.perf_counter() - audit_started, "sources_unchanged": stable_sources, "source_snapshot_file_count": len(source_snapshot_manifest), "source_hashes_end": hashes_end, "failure_count": len(failures), "has_supported_cases": has_supported, "validation_checks": counts["mutation_query_checks"], "validation_completed_without_errors": counts["validation_errors"] == 0, "passed_supported_cases": has_supported and not failures and counts["validation_errors"] == 0, "caveats": [protocol["mutation_caveat"], "An unsupported body is not a semantic failure; it remains in the coverage denominator.", "Validation may reject an unchanged result; false-stability would be unsound.", "Local CPU timings include no model token saving claim. Validation includes guard checks and code/argument binding; mutation oracle time includes independent serialization.", "Capture wall time includes core's first validation; repeated validation is reported separately.", "Only initial states and generic arguments; no original benchmark event trajectory or grader was run.", "Initially empty cart/order dictionaries receive no inserted typed record: this probe copies existing members, and does not invent new benchmark data."]}
    write_json(out / "summary.json", report)
    write_json(out / "artifact-hashes.json", {str(path.relative_to(out)): digest(path.read_bytes()) for path in sorted(out.glob("*.json*"))})
    print(json.dumps({k: v for k, v in report.items() if k != "source_hashes_end"}, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "runs/concord-read-contract-20261026"))
    parser.add_argument("--mutation-limit", type=int, default=48)
    parsed = parser.parse_args()
    if parsed.mutation_limit < 1:
        parser.error("mutation-limit must be positive")
    sys.exit(run(parsed))
