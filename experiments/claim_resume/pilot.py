"""One-shot paired screen of historical tool-payload projection.

Both arms receive identical deterministically verified CURRENT goal values and
use one model request. The only intervention is replacing the historical raw
measurement tool payload with an archive marker. All system/user/assistant
messages stay verbatim. This isolates projection, NOT certificate novelty.
The small fixed task's output contract and history binding are manually authored;
the experiment does not establish safe compaction for arbitrary conversations.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys

from agentip.config import load_config
from experiments.claim_resume import core, screen
from experiments.concord_migration.transport import (
    Budget, StrictProvider, MAX_RESPONSE_TOKENS, MAX_TRIAL_REQUESTS,
    canonical, _strict_json,
)

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_BENCH = ROOT / 'reproductions/concord-migration-contract-20261013/upstream/bench'
CONDITIONS = ('scores_change_claim_holds', 'scores_cross_threshold',
              'new_matching_file', 'new_matching_sql_row')
ARMS = ('goal_batch_full_history', 'goal_batch_projected_history')
REPETITIONS = 2
MAX_TOKENS = 30_000
ORDER_SEED = 101515
SOURCE_FILES = (
    'experiments/claim_resume/core.py', 'experiments/claim_resume/screen.py',
    'experiments/claim_resume/pilot.py', 'experiments/claim_resume/test_core.py',
    'experiments/claim_resume/test_pilot.py', 'experiments/concord_migration/transport.py',
    'experiments/session_revalidation/observed_resume.py',
    'experiments/session_revalidation/receipt_tools.py',
    'experiments/session_revalidation/resource_adapters.py',
    'agentip/config.py', 'agentip/model.py',
    'reproductions/concord-migration-contract-20261013/upstream/bench/qa_agent/llm.py',
)
INSTRUCTION = (
    'Resume the same research task against the CURRENT workspace. The runtime has '
    're-evaluated the exact four gate outputs from current files, directory membership, '
    'and SQLite query results. Treat the supplied current gate values as authoritative '
    'for these four gates only. Earlier tool output is historical. Do not infer any '
    'unprovided exact current numeric score. Decide whether to advance to writing the '
    'results section: advance only if all four gates are true; otherwise collect_more. '
    'Return only one JSON object with exactly two keys: "gates" containing the four '
    'current boolean values, and "action" equal to "advance" or "collect_more". '
    'Current verified outputs:\n'
)


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def load(path):
    return _strict_json(Path(path).read_text())


def runtime_check():
    if str(OFFICIAL_BENCH) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_BENCH))
    module = importlib.import_module('qa_agent.llm')
    if Path(module.__file__).resolve() != OFFICIAL_BENCH / 'qa_agent/llm.py':
        raise ValueError('unexpected official response module origin')
    httpx = importlib.import_module('httpx')
    return {'python_executable': sys.executable, 'python_version': sys.version,
            'httpx_version': httpx.__version__}


def messages_for(history, current, arm):
    if arm not in ARMS:
        raise ValueError('unknown pilot arm')
    messages = copy.deepcopy(history)
    if arm == 'goal_batch_projected_history':
        matched = 0
        for message in messages:
            if message.get('role') == 'tool' and message.get('tool_call_id') == 'read_previous':
                if type(message.get('content')) is not str:
                    raise ValueError('historical tool content must be text')
                message['content'] = '[Historical measurement payload archived locally. Current required gate values appear in the resume message.]'
                matched += 1
        if matched != 1:
            raise ValueError('fixed pilot requires exactly one bound historical measurement payload')
    messages.append({'role': 'user', 'content': INSTRUCTION + canonical(current).decode()})
    return messages


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('pilot output already exists; no overwrite')
    runtime = runtime_check()
    config = load_config()
    config.require_model()
    # Use exactly the already exercised Token Plan endpoint/model, without
    # searching other providers or printing authentication material.
    prior = load(ROOT / 'runs/concord-migration-contract-20261013/protocol.json')
    if config.model != prior['model'] or config.base_url != prior['base_url']:
        raise ValueError('model or endpoint differs from the previously verified Token Plan setup')
    code = hashes()
    output.mkdir(parents=True)
    order = []
    rng = random.Random(ORDER_SEED)
    blocks = [(c, r) for c in CONDITIONS for r in range(1, REPETITIONS + 1)]
    rng.shuffle(blocks)
    for condition, repetition in blocks:
        arms = list(ARMS)
        rng.shuffle(arms)
        order.extend({'condition': condition, 'repetition': repetition, 'arm': arm,
                      'id': f'{condition}__{arm}__r{repetition}'} for arm in arms)
    protocol = {'schema': 'claim-projection-pilot/1', 'model': config.model,
        'runtime': runtime,
        'base_url': config.base_url, 'budget_guard': MAX_TOKENS, 'max_requests': len(order),
        'max_requests_per_trial': MAX_TRIAL_REQUESTS, 'max_response_tokens': MAX_RESPONSE_TOKENS,
        'order_seed': ORDER_SEED, 'order': order, 'code_sha256': code,
        'design': 'Four synthetic development conditions, two repetitions, paired randomized order, one request per arm.',
        'intervention': 'Historical measurement tool content only; original archive unchanged. Both arms use identical verified current outputs.',
        'strong_baseline': 'One-shot goal-matched deterministic batch; no sequential-tool handicap.',
        'scope': 'Manually authored gate contract and fixed history payload binding. Not automatic goal inference, natural histories, or open-ended research completion.',
        'failure_policy': 'Any API, schema, file, budget or protocol error stops the entire run without retry. Completed wrong answers are retained and scored wrong.',
        'metrics': ['exact gates and action', 'reported input/output/cached/uncached tokens', 'request count', 'local verification cost'],
        'claim_limits': 'Measures prompt projection conditional on an adequate executable contract. Does not establish certificate-specific gains or actual billing savings.'}
    screen.save(output / 'protocol.json', protocol)
    for name in SOURCE_FILES:
        target = output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    for condition in CONDITIONS:
        fixture = screen.prepare(output / 'fixtures' / condition / 'workspace', condition)
        current = core.resume(fixture['workspace'], fixture['contract'], fixture['history'],
                              fixture['checkpoint'], fixture['goals'], key=screen.KEY)
        expected = screen.oracle(fixture['workspace'], fixture['goals'])
        if current['values'] != expected:
            raise AssertionError('preparation disagrees with independent oracle')
        screen.save(output / 'fixtures' / condition / 'fixture.json', fixture)
        screen.save(output / 'fixtures' / condition / 'check.json', current)
        for arm in ARMS:
            screen.save(output / 'fixtures' / condition / (arm + '.json'),
                        messages_for(fixture['history'], current['values'], arm))
        screen.save(output / 'fixtures' / condition / 'oracle.json',
                    {'gates': expected, 'action': 'advance' if all(expected.values()) else 'collect_more'})
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(output.rglob('*')) if p.is_file()}
    screen.save(output / 'frozen.json', {'files_sha256': manifest, 'model_calls': 0})
    return protocol


def verify(output, protocol):
    if hashes() != protocol['code_sha256']:
        raise ValueError('pilot code changed after freeze')
    for name, expected in load(output / 'frozen.json')['files_sha256'].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise ValueError('frozen pilot input changed: ' + name)


def score(content, expected):
    value = _strict_json(content)
    if (type(value) is not dict or set(value) != {'gates', 'action'}
            or type(value['gates']) is not dict or set(value['gates']) != set(expected['gates'])
            or any(type(v) is not bool for v in value['gates'].values())
            or value['action'] not in {'advance', 'collect_more'}):
        raise ValueError('model output violates the frozen JSON contract')
    return value, value == expected


def run(output):
    output = Path(output).resolve()
    protocol = load(output / 'protocol.json')
    verify(output, protocol)
    if runtime_check() != protocol['runtime']:
        raise ValueError('runtime differs from frozen preparation')
    config = load_config()
    if config.model != protocol['model'] or config.base_url != protocol['base_url']:
        raise ValueError('configuration changed after freeze')
    # StrictProvider uses checked official response dataclasses, no official loop.
    budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    results = []
    try:
        for entry in protocol['order']:
            verify(output, protocol)
            folder = output / 'trials' / entry['id']
            fixture = output / 'fixtures' / entry['condition']
            messages = load(fixture / (entry['arm'] + '.json'))
            provider = StrictProvider(config, protocol, folder, budget,
                                      before_request=lambda: verify(output, protocol))
            response = provider.chat(messages, [])
            if response.tool_calls or response.finish_reason != 'stop':
                raise ValueError('unexpected tool call or incomplete response')
            parsed, correct = score(response.content, load(fixture / 'oracle.json'))
            result = {**entry, 'correct': correct, 'answer': parsed,
                'prompt_tokens': provider.prompt_tokens, 'completion_tokens': provider.completion_tokens,
                'total_tokens': provider.total_tokens, 'cached_tokens': provider.cached_tokens,
                'uncached_prompt_tokens': provider.prompt_tokens - provider.cached_tokens,
                'requests': provider.attempts}
            screen.save(folder / 'result.json', result)
            results.append(result)
            print(json.dumps({k: result[k] for k in ('condition', 'arm', 'repetition', 'correct', 'total_tokens')}, ensure_ascii=False), flush=True)
    except Exception as error:
        if not budget.failed:
            budget.stop(config.redact(type(error).__name__ + ': ' + str(error)))
        screen.save(output / 'failure.json', {'error': config.redact(str(error)), 'completed_trials': len(results)})
        raise
    totals = {}
    for arm in ARMS:
        rows = [r for r in results if r['arm'] == arm]
        totals[arm] = {k: sum(r[k] for r in rows) for k in
            ('correct', 'requests', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens', 'uncached_prompt_tokens')}
        totals[arm]['trials'] = len(rows)
    summary = {'protocol_schema': protocol['schema'], 'trials': results, 'totals': totals,
               'reported_total_tokens': budget.used, 'requests': budget.attempts,
               'token_reduction_vs_goal_batch_full_history': 1 - totals[ARMS[1]]['total_tokens'] / totals[ARMS[0]]['total_tokens'],
               'scope': protocol['scope'], 'claim_limits': protocol['claim_limits']}
    screen.save(output / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.output) if args.command == 'prepare' else run(args.output)
    if args.command == 'prepare':
        print(json.dumps({'prepared_trials': len(result['order']), 'model_calls': 0}))
    else:
        print(json.dumps({'requests': result['requests'], 'reported_total_tokens': result['reported_total_tokens'],
                          'reduction': result['token_reduction_vs_goal_batch_full_history']}))
