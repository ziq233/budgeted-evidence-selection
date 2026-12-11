"""Frozen actual-API comparison with predeclared identical-prompt deduplication.

All arms share the same current artifact-producing execution. If ordinary and
evidence-driven clearing generate identical messages, they share a measurement,
not two independent results. Shared usage must not be summed or counted as free.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.claim_resume.pilot import runtime_check
from experiments.concord_migration.transport import Budget, StrictProvider, MAX_TRIAL_REQUESTS, MAX_RESPONSE_TOKENS, canonical, _strict_json
from experiments.script_resume import task, workflow

REPETITIONS = 2
MAX_TOKENS = 60_000
SEED = 101517
SOURCES = [
    'experiments/script_resume/__init__.py', 'experiments/script_resume/worker.py',
    'experiments/script_resume/workflow.py', 'experiments/script_resume/task.py',
    'experiments/script_resume/pilot.py', 'experiments/script_resume/test_workflow.py',
    'experiments/script_resume/audit.py', 'experiments/claim_resume/pilot.py',
    'experiments/claim_resume/core.py', 'experiments/claim_resume/screen.py',
    'experiments/session_revalidation/observed_resume.py',
    'experiments/session_revalidation/receipt_tools.py',
    'experiments/session_revalidation/resource_adapters.py',
    'experiments/concord_migration/transport.py', 'agentip/config.py', 'agentip/model.py',
    'reproductions/concord-migration-contract-20261013/upstream/bench/qa_agent/llm.py',
    'examples/continuation/clean_sales.py', 'examples/continuation/summarize_sales.py',
    'examples/continuation/task.md', 'examples/sales.csv',
]


def load(path):
    return _strict_json(Path(path).read_text())


def hashes():
    return {name: hashlib.sha256((task.ROOT / name).read_bytes()).hexdigest() for name in SOURCES}


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('output already exists; choose a new run directory')
    runtime = runtime_check()
    config = load_config()
    config.require_model()
    prior = load(task.ROOT / 'runs/concord-migration-contract-20261013/protocol.json')
    if config.model != prior['model'] or config.base_url != prior['base_url']:
        raise ValueError('endpoint or model differs from the previously verified Token Plan setup')
    output.mkdir(parents=True)
    code = hashes()
    for name in SOURCES:
        target = output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((task.ROOT / name).read_bytes())
    cases = [task.prepare_case(output / 'cases' / condition, condition) for condition in task.CONDITIONS]
    rng = random.Random(SEED)
    blocks = [(row, repeat) for row in cases for repeat in range(1, REPETITIONS + 1)]
    rng.shuffle(blocks)
    order = []
    for row, repeat in blocks:
        groups = {}
        for arm in task.ARMS:
            digest = row['projections'][arm]['messages_sha256']
            groups.setdefault(digest, []).append(arm)
        entries = [{'condition': row['condition'], 'repetition': repeat, 'arm': arms[0],
                    'equivalent_arms': arms, 'messages_sha256': digest,
                    'id': f'{row["condition"]}__{arms[0]}__r{repeat}'} for digest, arms in groups.items()]
        rng.shuffle(entries)
        order.extend(entries)
    protocol = {'schema': 'existing-script-projection/1', 'model': config.model, 'base_url': config.base_url,
        'runtime': runtime, 'code_sha256': code, 'budget_guard': MAX_TOKENS, 'max_requests': len(order),
        'max_response_tokens': MAX_RESPONSE_TOKENS, 'max_requests_per_trial': MAX_TRIAL_REQUESTS,
        'seed': SEED, 'repetitions': REPETITIONS, 'order': order, 'logical_trials': len(cases) * len(task.ARMS) * REPETITIONS,
        'scope': 'One existing synthetic sales task, two unchanged scripts, three controlled drift conditions. Actual artifacts; scripted historical orchestration.',
        'arms': {'full': 'Retain every historical tool payload.',
                 'ordinary_clear': 'Replace every historical tool payload with the same archive marker.',
                 'evidence_clear': 'Replace bound historical tool payloads whose resources lie in the freshly verified goal ancestry.'},
        'common_execution': 'Identical observed batch replay, current summary values, HTML verification and original user constraints for all arms.',
        'deduplication': 'Within a condition/repetition, byte-identical message arrays use one actual API call shared by the named arms; not independent replications or zero-cost extra samples.',
        'metrics': ['current final answer accuracy', 'artifact correctness', 'reported input/output/cached tokens', 'local replay and verification work', 'source modifications and registration'],
        'failure_policy': 'Any API/schema/budget/runtime/freeze error stops the run without retry. Completed wrong answers are retained.',
        'claim_limits': 'Does not establish general script coverage, natural history performance, novel dependency tracking, or superiority to equivalent ordinary clearing.'}
    task.save(output / 'protocol.json', protocol)
    task.save(output / 'preflight.json', {'model_calls': 0, 'cases': cases,
        'actual_planned_requests': len(order), 'logical_trials': protocol['logical_trials']})
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(output.rglob('*')) if p.is_file()}
    task.save(output / 'frozen.json', {'files_sha256': manifest})
    return protocol


def verify(output, protocol):
    if hashes() != protocol['code_sha256']:
        raise ValueError('implementation or original examples changed after freeze')
    for name, expected in load(output / 'frozen.json')['files_sha256'].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise ValueError('frozen trial input changed: ' + name)


def score(content, expected):
    value = _strict_json(content)
    if (type(value) is not dict or set(value) != {'valid_rows', 'monthly', 'total', 'report_exists'}
            or type(value['valid_rows']) is not int or type(value['monthly']) is not dict
            or type(value['total']) is not str or type(value['report_exists']) is not bool
            or any(type(v) is not str for v in value['monthly'].values())):
        raise ValueError('final answer violates the fixed JSON schema')
    return value, value == expected


def aggregate(rows):
    totals = {}
    for arm in task.ARMS:
        selected = [row for row in rows if arm in row['equivalent_arms']]
        totals[arm] = {field: sum(row[field] for row in selected) for field in
                      ('correct', 'requests', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens', 'uncached_prompt_tokens')}
        totals[arm]['shared_measurement'] = any(len(row['equivalent_arms']) > 1 for row in selected)
        totals[arm]['warning'] = 'Arm views may share requests; do not sum these totals across arms.'
    return totals


def run(output):
    output = Path(output).resolve()
    protocol = load(output / 'protocol.json')
    verify(output, protocol)
    if runtime_check() != protocol['runtime']:
        raise ValueError('Python environment differs from frozen preparation')
    config = load_config()
    if config.model != protocol['model'] or config.base_url != protocol['base_url']:
        raise ValueError('provider differs from frozen preparation')
    budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    results = []
    try:
        for entry in protocol['order']:
            verify(output, protocol)
            folder = output / 'trials' / entry['id']
            case = output / 'cases' / entry['condition']
            messages = load(case / (entry['arm'] + '.json'))
            for arm in entry['equivalent_arms']:
                if load(case / (arm + '.json')) != messages:
                    raise ValueError('a shared measurement has unequal inputs')
            provider = StrictProvider(config, protocol, folder, budget, before_request=lambda: verify(output, protocol))
            response = provider.chat(messages, [])
            if response.tool_calls or response.finish_reason != 'stop':
                raise ValueError('unexpected tool call or incomplete final response')
            answer, correct = score(response.content, load(case / 'oracle.json'))
            row = {**entry, 'correct': correct, 'answer': answer, 'requests': provider.attempts,
                   'prompt_tokens': provider.prompt_tokens, 'completion_tokens': provider.completion_tokens,
                   'total_tokens': provider.total_tokens, 'cached_tokens': provider.cached_tokens,
                   'uncached_prompt_tokens': provider.prompt_tokens - provider.cached_tokens}
            task.save(folder / 'result.json', row)
            results.append(row)
            print(json.dumps({k: row[k] for k in ('condition', 'equivalent_arms', 'repetition', 'correct', 'total_tokens')}, ensure_ascii=False), flush=True)
    except Exception as error:
        if not budget.failed:
            budget.stop(config.redact(type(error).__name__ + ': ' + str(error)))
        task.save(output / 'failure.json', {'error': config.redact(str(error)), 'completed_unique_requests': len(results)})
        raise
    totals = aggregate(results)
    summary = {'trials': results, 'arm_views': totals, 'actual_requests': budget.attempts,
        'reported_total_tokens': budget.used, 'logical_trials': protocol['logical_trials'],
        'ordinary_vs_full_total_reduction': 1 - totals['ordinary_clear']['total_tokens'] / totals['full']['total_tokens'],
        'evidence_vs_ordinary_total_reduction': 1 - totals['evidence_clear']['total_tokens'] / totals['ordinary_clear']['total_tokens'],
        'scope': protocol['scope'], 'deduplication': protocol['deduplication'], 'claim_limits': protocol['claim_limits']}
    task.save(output / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = prepare(args.output) if args.command == 'prepare' else run(args.output)
    fields = ('max_requests', 'logical_trials') if args.command == 'prepare' else ('actual_requests', 'reported_total_tokens', 'ordinary_vs_full_total_reduction', 'evidence_vs_ordinary_total_reduction')
    print(json.dumps({k: result[k] for k in fields}, ensure_ascii=False))
