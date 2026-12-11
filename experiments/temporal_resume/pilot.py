"""Small actual-API diagnostic after frozen mixed-history evidence screening."""
import argparse
import hashlib
from pathlib import Path
import random

from agentip.config import load_config
from experiments.claim_resume.pilot import runtime_check
from experiments.concord_migration.transport import Budget, StrictProvider, MAX_RESPONSE_TOKENS, MAX_TRIAL_REQUESTS, canonical, _strict_json
from experiments.script_resume import pilot as previous, task, workflow
from experiments.temporal_resume import screen

QUERIES = ['sales_comparison', 'study_first']
ARMS = ['full', 'evidence_clear', 'task_time_retrieval', 'field_retrieval', 'temporal_fields']
MAX_TOKENS = 30_000
SEED = 101519


def source_names():
    return sorted(set(previous.SOURCES + [p.relative_to(task.ROOT).as_posix()
                  for p in (task.ROOT / 'experiments/temporal_resume').glob('*.py')]))


def prepare(output, screening):
    output, screening = Path(output).resolve(), Path(screening).resolve()
    if output.exists():
        raise FileExistsError('pilot output exists; no overwrite')
    verify_screen(screening)
    runtime = runtime_check()
    config = load_config()
    config.require_model()
    prior = screen.load(task.ROOT / 'runs/existing-script-projection-20261015-v2/protocol.json')
    if (config.model, config.base_url) != (prior['model'], prior['base_url']):
        raise ValueError('model or Token Plan endpoint changed')
    output.mkdir(parents=True)
    code = {}
    for name in source_names():
        raw = (task.ROOT / name).read_bytes()
        destination = output / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        code[name] = hashlib.sha256(raw).hexdigest()
    order = []
    for query in QUERIES:
        case = screening / 'cases' / ('changed__' + query)
        groups = {}
        for arm in ARMS:
            messages = screen.load(case / (arm + '.json'))
            screen.save(output / 'cases' / query / (arm + '.json'), messages)
            groups.setdefault(workflow.digest(messages), []).append(arm)
        for name in ['oracle.json', 'contract.json', 'metrics.json']:
            screen.save(output / 'cases' / query / name, screen.load(case / name))
        for digest, arms in groups.items():
            order.append({'query': query, 'arm': arms[0], 'equivalent_arms': arms,
                          'messages_sha256': digest, 'id': query + '__' + arms[0]})
    random.Random(SEED).shuffle(order)
    protocol = {'schema': 'temporal-pilot/1', 'model': config.model, 'base_url': config.base_url,
                'runtime': runtime, 'code_sha256': code, 'budget_guard': MAX_TOKENS,
                'max_requests': len(order), 'max_response_tokens': MAX_RESPONSE_TOKENS,
                'max_requests_per_trial': MAX_TRIAL_REQUESTS, 'order': order,
                'logical_trials': len(QUERIES) * len(ARMS), 'seed': SEED,
                'screen_path': str(screening),
                'screen_manifest_sha256': hashlib.sha256((screening / 'frozen.json').read_bytes()).hexdigest(),
                'scope': 'Two diagnostic synthetic mixed-history queries, one response per unique prompt. Same current evidence and historical source/time/field contract for all selectors.',
                'failure_policy': 'API, schema, budget or integrity errors stop without retry. Explicit missing_evidence is recorded as an incomplete task, not a correct answer.',
                'deduplication': 'Byte-identical field retrieval and temporal selection share one actual request; not independent samples.',
                'claim_limits': 'Not a statistical benchmark, autonomous agent evaluation, natural-language goal extraction, or a superiority claim over field-aware retrieval.'}
    screen.save(output / 'protocol.json', protocol)
    screen.save(output / 'outbound_review.json', {
        'unique_messages': len(order), 'content_scope':
        'Only two unchanged public teaching scripts, synthetic sales/summary/HTML, synthetic study/inventory/reading/meeting JSON and scripted task messages. No backend files, runtime receipt paths, config source or credentials in message bodies.',
        'credential_body_check': 'Each prepared message body checked for the configured API credential; transport checks again.',
        'cases': [{'id': e['id'], 'bytes': len(canonical(screen.load(output / 'cases' / e['query'] / (e['arm'] + '.json'))))} for e in order]})
    for entry in order:
        body = canonical(screen.load(output / 'cases' / entry['query'] / (entry['arm'] + '.json')))
        if config.api_key.encode() in body:
            raise ValueError('credential appears in prepared body')
    files = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(output.rglob('*')) if p.is_file()}
    screen.save(output / 'frozen.json', {'files_sha256': files})
    return protocol


def verify_screen(output):
    manifest = screen.load(output / 'frozen.json')
    for name, expected in manifest['files_sha256'].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise ValueError('screen artifact changed: ' + name)
    for name, expected in manifest['source_sha256'].items():
        if hashlib.sha256((task.ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('screen source changed: ' + name)


def verify(output, protocol):
    for name, expected in protocol['code_sha256'].items():
        if hashlib.sha256((task.ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('pilot source changed: ' + name)
    for name, expected in screen.load(output / 'frozen.json')['files_sha256'].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise ValueError('pilot input changed: ' + name)
    source = Path(protocol['screen_path'])
    if hashlib.sha256((source / 'frozen.json').read_bytes()).hexdigest() != protocol['screen_manifest_sha256']:
        raise ValueError('screen manifest changed')
    verify_screen(source)


def score(content, expected):
    value = _strict_json(content)
    if not isinstance(value, dict) or set(value) != {'status', 'answer'}:
        raise ValueError('response must have exactly status and answer')
    if value['status'] == 'missing_evidence' and value['answer'] is None:
        return value, False
    if value['status'] != 'ok' or not isinstance(value['answer'], dict) or set(value['answer']) != set(expected):
        raise ValueError('invalid answer schema')
    if any(type(value['answer'][key]) is not type(wanted) for key, wanted in expected.items()):
        raise ValueError('invalid answer field types')
    return value, value['answer'] == expected


def aggregate(rows):
    return {arm: {key: sum(row[key] for row in rows if arm in row['equivalent_arms'])
                  for key in ['correct', 'requests', 'prompt_tokens', 'completion_tokens',
                              'total_tokens', 'cached_tokens', 'uncached_prompt_tokens']}
            for arm in ARMS}


def run(output):
    output = Path(output).resolve()
    protocol = screen.load(output / 'protocol.json')
    verify(output, protocol)
    if runtime_check() != protocol['runtime']:
        raise ValueError('runtime changed after freeze')
    config = load_config()
    budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    rows = []
    try:
        for entry in protocol['order']:
            verify(output, protocol)
            case, folder = output / 'cases' / entry['query'], output / 'trials' / entry['id']
            messages = screen.load(case / (entry['arm'] + '.json'))
            if any(screen.load(case / (arm + '.json')) != messages for arm in entry['equivalent_arms']):
                raise ValueError('shared arms differ')
            provider = StrictProvider(config, protocol, folder, budget, before_request=lambda: verify(output, protocol))
            response = provider.chat(messages, [])
            if response.tool_calls or response.finish_reason != 'stop':
                raise ValueError('incomplete final response')
            answer, correct = score(response.content, screen.load(case / 'oracle.json'))
            row = {**entry, 'answer': answer, 'correct': correct, 'requests': provider.attempts,
                   'prompt_tokens': provider.prompt_tokens, 'completion_tokens': provider.completion_tokens,
                   'total_tokens': provider.total_tokens, 'cached_tokens': provider.cached_tokens,
                   'uncached_prompt_tokens': provider.prompt_tokens - provider.cached_tokens}
            screen.save(folder / 'result.json', row)
            rows.append(row)
            print(canonical({k: row[k] for k in ['query', 'equivalent_arms', 'correct', 'total_tokens']}).decode(), flush=True)
    except Exception as error:
        if not budget.failed:
            budget.stop(config.redact(type(error).__name__ + ': ' + str(error)))
        screen.save(output / 'failure.json', {'error': config.redact(str(error)), 'completed_unique_requests': len(rows)})
        raise
    result = {'trials': rows, 'arm_views': aggregate(rows), 'actual_requests': budget.attempts,
              'reported_total_tokens': budget.used, 'logical_trials': protocol['logical_trials'],
              'scope': protocol['scope'], 'deduplication': protocol['deduplication']}
    screen.save(output / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--screen')
    args = parser.parse_args()
    result = prepare(args.output, args.screen) if args.command == 'prepare' else run(args.output)
    keys = ['max_requests', 'logical_trials', 'budget_guard'] if args.command == 'prepare' else ['actual_requests', 'reported_total_tokens', 'arm_views']
    print(canonical({k: result[k] for k in keys}).decode())
