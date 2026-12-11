"""Freeze document splits, evaluate coverage, then run paired held-out continuations."""
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import sys

from agentip.config import load_config
from experiments.concord_migration.transport import Budget, canonical, strict_usage
from experiments.concord_tree_binding_20261105.wire import parse
from experiments.concord_tree_native_branch_20261111 import pilot as native
from qa_agent.llm import LLMResponse, ToolCall
from . import fixtures, routing

ARMS = routing.ARMS
PREVIOUS = native.ROOT / "runs/concord-tree-native-branch-20261111-v4-schema"
BUDGETS = (1200, native.BYTE_BUDGET)


def source_hashes():
    files = {Path(__file__).resolve()}
    for name, module in tuple(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if name.startswith(("experiments.", "agentip.")) and file:
            path = Path(file).resolve()
            if path.suffix == ".py" and path.is_relative_to(native.ROOT):
                files.add(path)
    return {str(p.relative_to(native.ROOT)): native.sha(p) for p in sorted(files)}


def coverage(case, state, budget, methods):
    public = native.view(case["snapshots"][state])
    required = set(case["evaluator"][state]["required_ids"])
    values = {}
    for arm, select in methods.items():
        out = select(public, budget)
        selected = set(out["selected_ids"])
        values[arm] = {
            "covered": required <= selected, "bytes": out["charged_bytes"],
            "selected_ids": out["selected_ids"], "missing": sorted(required - selected),
            "bindings": sum(map(len, out.get("bindings", []))),
        }
    return {"id": case["id"], "state": state, "budget": budget,
            "split": case.get("split", "previous_development"), "arms": values}


def aggregate_coverage(rows):
    result = {}
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["split"]}/{row["budget"]}'].append(row)
    for key, group in groups.items():
        result[key] = {"states": len(group), "families": len({row["id"] for row in group}),
                       "arms": {arm: {
                           "covered": sum(r["arms"][arm]["covered"] for r in group),
                           "evidence_bytes": sum(r["arms"][arm]["bytes"] for r in group),
                           "bindings": sum(r["arms"][arm]["bindings"] for r in group),
                       } for arm in ARMS[1:]}}
    return result


def prepare(output):
    config = load_config()
    config.require_model()
    official = native.verify_official()
    cases = fixtures.cases()
    counts = Counter(case["split"] for case in cases)
    if counts != {"development": 42, "validation": 12, "test": 6}:
        raise ValueError("Expected the fixed 7:2:1 family split")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate document family ID")
    if native.sha(Path(routing.frozen.__file__)) != native.load(native.FROZEN_SELECTOR)["source_hashes"][
            str(Path(routing.frozen.__file__).relative_to(native.ROOT))]:
        raise ValueError("Frozen November 7 selection kernel changed")

    output.mkdir(parents=True, exist_ok=False)
    native.save(output / "cases.json", cases)
    tests = [(i, state) for i, case in enumerate(cases) if case["split"] == "test" for state in fixtures.STATES]
    base_order = list(permutations(ARMS))[:]
    trials = [{"case_index": i, "state": state, "arm": arm}
              for j, (i, state) in enumerate(tests)
              for arm in base_order[(j * 37) % len(base_order)]]
    protocol = {
        "model": config.model, "base_url": config.base_url, "max_requests": 180, "budget_guard": 300000,
        "arms": ARMS, "trials": trials, "wire": "schema", "source_hashes": source_hashes(),
        "official": official, "cases_sha256": native.sha(output / "cases.json"),
        "primary_budget": native.BYTE_BUDGET, "offline_budgets": BUDGETS,
        "split_unit": "document family; all question, reference and mutation variants together",
        "scope": "60 generated document families, three rule mechanisms and shared renderer. "
                 "Exact-title, alias, direct-lookup, same-source and cross-source cases. "
                 "Neighbor mentions stress lexical scope confusion. Test is six unseen families; "
                 "all three updates, five paired methods, one replicate per state. "
                 "Same native continuation and strict JSON wire as previous pilot.",
        "selection": "Candidate receives only public current nodes and the question. No scorer labels. "
                     "Phrase and old tree change only the binding function; unbound disables bindings in the same kernel.",
        "stop": "One-shot batch. Stop on the first protocol, tool or invariant error.",
    }
    native.save(output / "protocol.json", protocol)
    for name, digest in protocol["source_hashes"].items():
        payload = (native.ROOT / name).read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError("Source changed while freezing: " + name)
        path = output / "code_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(payload)

    methods = routing.projectors()
    old = native.load(PREVIOUS / "cases.json")
    pairs = old + [(case, state) for case in cases for state in fixtures.STATES]
    rows = [coverage(case, state, budget, methods) for case, state in pairs for budget in BUDGETS]
    native.save(output / "coverage.json", rows)
    native.save(output / "coverage-summary.json", aggregate_coverage(rows))

    def fake_chat(_messages, _tools):
        return LLMResponse("", [ToolCall("offline-answer", "answer", {"text": "{}"})])

    checks = {}
    for i, state in tests:
        key = f"{i}--{state}"
        current = {}
        for arm in ARMS:
            _, records, freshness = native.run_trial(cases[i], state, arm,
                output / "preflight" / key / arm, fake_chat, "schema", projectors=methods)
            current[arm] = {"record": records[0], "freshness": freshness}
        stock = current["stock"]["record"]
        if stock["stock_sha256"] != stock["sent_sha256"] or any(
            entry["record"]["stock_sha256"] != stock["stock_sha256"]
            or entry["freshness"] != current["stock"]["freshness"] for entry in current.values()
        ):
            raise ValueError("Official starting observations differ among arms")
        checks[key] = current
    native.save(output / "preflight.json", checks)
    print(f"Frozen {dict(counts)}; {len(tests)} held-out states and {len(trials)} preflight trials passed", flush=True)


def frozen_run(output):
    protocol, cases, checks = (native.load(output / name) for name in
                               ("protocol.json", "cases.json", "preflight.json"))
    if native.sha(output / "cases.json") != protocol["cases_sha256"] or native.verify_official() != protocol["official"]:
        raise ValueError("Frozen fixtures or official source changed")
    for name, digest in protocol["source_hashes"].items():
        if native.sha(native.ROOT / name) != digest or native.sha(output / "code_snapshot" / name) != digest:
            raise ValueError("Frozen source changed: " + name)
    return protocol, cases, checks


def evaluate(case, state, result, provider, records, freshness):
    answer = native._strict_json(result.final_answer)
    expected = case["evaluator"][state]["answers"]
    if set(answer) != set(expected) or asdict(provider.usage) != asdict(result.token_usage):
        raise ValueError("Answer keys or native usage differ from declared contract")
    return {"case": case["id"], "domain": case["domain"], "state": state,
            "question_style": case["question_style"], "correct": answer == expected,
            "answer": answer, "expected": expected, "requests": provider.responses,
            "rereads": sum(call.tool_name == "read_file" for event in result.events for call in event.tool_calls)
                       - len(freshness),
            "total_tokens": provider.total_tokens, "uncached_input": provider.prompt_tokens-provider.cached_tokens,
            "old_answer_used": state != "unrelated_changed" and answer != expected
                               and answer == case["evaluator"]["initial"]["answers"],
            "native_wire_inputs": len(records)}


def execute(output):
    protocol, cases, checks = frozen_run(output)
    config = load_config()
    budget = Budget(output, protocol["budget_guard"], protocol["max_requests"])
    methods = routing.projectors()
    completed = []
    trial = None
    try:
        for trial in protocol["trials"]:
            i, state, arm = (trial[k] for k in ("case_index", "state", "arm"))
            case = cases[i]
            if case["split"] != "test":
                raise ValueError("Live confirmation is restricted to frozen test families")
            folder = output / "trials" / f"{i}--{state}--{arm}"
            initial = case["snapshots"]["initial"]
            provider = native.SchemaProvider(config, protocol, folder, budget, initial["question"],
                                             tuple(native.documents(initial)))
            result, records, freshness = native.run_trial(case, state, arm, folder / "workspace",
                provider.chat, "schema", projectors=methods)
            check = checks[f"{i}--{state}"][arm]
            if records[0] != check["record"] or freshness != check["freshness"] or len(records) != provider.responses:
                raise ValueError("Live trajectory differs from offline preparation")
            score = {"arm": arm, **evaluate(case, state, result, provider, records, freshness)}
            native.save(folder / "result.json", {"score": score, "records": records, "freshness": freshness})
            completed.append(score)
            print(f'{len(completed)}/{len(protocol["trials"])} {case["id"]} {state} {arm} '
                  f'{score["correct"]} {score["total_tokens"]}', flush=True)
    except Exception as exc:
        reason = config.redact(type(exc).__name__ + ": " + str(exc))
        budget.stop(reason)
        native.save(output / "failure.json", {"error": reason, "trial": trial, "completed": completed})
        raise RuntimeError(reason) from None
    totals = {arm: {field: sum(row[field] for row in completed if row["arm"] == arm)
                    for field in ("correct", "old_answer_used", "requests", "rereads", "total_tokens", "uncached_input")}
              for arm in ARMS}
    if sum(t["total_tokens"] for t in totals.values()) != budget.used or sum(t["requests"] for t in totals.values()) != budget.responses:
        raise ValueError("Completed trial totals do not reconcile with provider usage")
    native.save(output / "summary.json", {"status": "completed", "arms": totals, "trials": completed})


def audit(output):
    protocol, cases, _ = frozen_run(output)
    summary = native.load(output / "summary.json")
    methods = routing.projectors()
    usage = Counter()
    scores = []
    with TemporaryDirectory(prefix="concord-scope-audit-") as temporary:
        for trial in protocol["trials"]:
            i, state, arm = (trial[k] for k in ("case_index", "state", "arm"))
            case = cases[i]
            folder = output / "trials" / f"{i}--{state}--{arm}"
            initial = case["snapshots"]["initial"]

            def replay(_cfg, _protocol, path, _budget, messages, schema, thinking, _before):
                request = native.load(folder / path.name / "requests.jsonl")
                response = native.load(folder / path.name / "responses.jsonl")
                payload = request["payload"]
                if payload["messages"] != messages or payload["response_format"]["json_schema"]["schema"] != schema:
                    raise ValueError("Recorded wire inputs did not replay")
                if sha256(canonical(payload)).hexdigest() != request["payload_sha256"] or sha256(
                    response["raw_response"].encode()).hexdigest() != response["raw_response_sha256"]:
                    raise ValueError("Recorded wire digest mismatch")
                body = native._strict_json(response["raw_response"])
                used = body["usage"]
                cached = strict_usage(used)
                usage.update({k: used[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")})
                usage.update({"cached_tokens": cached, "requests": 1})
                return parse(body, schema), {**used, "cached_tokens": cached}

            provider = native.SchemaProvider(None, protocol, folder, None, initial["question"],
                                             tuple(native.documents(initial)))
            with patch.object(native, "schema_request", replay):
                result, records, freshness = native.run_trial(case, state, arm,
                    Path(temporary) / folder.name, provider.chat, "schema", projectors=methods)
            score = {"arm": arm, **evaluate(case, state, result, provider, records, freshness)}
            if native.load(folder / "result.json") != {"score": score, "records": records, "freshness": freshness}:
                raise ValueError("Recorded trial differs from replay")
            scores.append(score)
    ledger = native.load(output / "usage.json")
    if (summary["trials"] != scores or ledger["responses"] != usage["requests"] or not ledger["accounting_complete"]
        or any(ledger["reported_"+field] != usage[field] for field in
               ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"))):
        raise ValueError("Summary or ledger does not reconcile")
    native.save(output / "audit.json", {"status": "passed", "replayed_trials": len(scores),
                                       "reconciled_usage": dict(usage), "new_model_requests": 0})
    print(f"Audit passed {len(scores)} trials, {usage['requests']} requests, {usage['total_tokens']} tokens", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "live", "audit"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "live": execute, "audit": audit}[args.command](args.output.resolve())
