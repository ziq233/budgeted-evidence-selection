"""Prespecified native multi-user TaskSandbox screen; no artificial warmups.

Official tasks, original tools, user simulator and grading are retained. Three
arms start independently, pay their entire lifecycle and use the same generic
guidance. This is an exploratory five-configuration screen, not noninferiority
proof or an experiment on the model's intrinsic decoding throughput.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time
import uuid
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from openai import NOT_GIVEN
from openai.types.chat import ChatCompletion

from agentip.config import load_config
from agentip.model import NoRedirect, assistant_message
from experiments.concord_migration.transport import canonical, strict_usage
from experiments.concord_temporal import pilot as original
from .projection import CacheRepairProjection, MODES, GUIDANCE
from tool_sandbox.common.execution_context import ExecutionContext
from tool_sandbox.common.scenario import ScenarioResult

ROOT = original.ROOT
SALT = 'native-cache-repair-screen-20261029-v1'


def dump(path, value):
    Path(path).write_bytes(canonical(value) + b'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contexts():
    return original.named_multiple_user_turn_scenarios(original.ToolBackend.DEFAULT)


def initial_hash(scenario):
    return hashlib.sha256(canonical(scenario.starting_context.to_dict(serialize_console=False))).hexdigest()


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    upstream = original.verify_upstream()
    config = replace(load_config(), enable_thinking=False)
    config.require_model()
    calibration = ROOT / 'runs/concord-cache-calibration-20261029/summary.json'
    if not json.loads(calibration.read_text())['observational_gate_passed']:
        raise RuntimeError('Cache behavior calibration did not pass')
    scenarios = contexts()
    metadata = {name: list(sc.starting_context.tool_allow_list or []) for name, sc in scenarios.items()}
    # Select solely by original public task ID/tool allow-list, before reading
    # conversations, scoring milestones, initial records or model results.
    eligible = [name for name, allowed in metadata.items()
                if not name.endswith('_alt') and name not in original.SCENARIOS
                and set(allowed).intersection({'search_contacts', 'search_messages'})]
    selected = sorted(eligible, key=lambda name: hashlib.sha256((SALT + name).encode()).hexdigest())
    if len(selected) != 5:
        raise ValueError('Expected all five eligible unrun original task configurations')
    dump(output / 'selection.json', {'salt': SALT, 'population': metadata,
        'excluded_previously_run': list(original.SCENARIOS), 'selected': selected,
        'rule': 'All primary non-alt task IDs with at least one supported read; exclude two previously run IDs',
        'limitation': 'Some configurations share task families with earlier work; not five novel independent domains.'})
    # Upstream creates message timestamps from datetime.now(). Persist the exact
    # unmodified initial worlds rather than regenerating different worlds live.
    initial_contexts = {name: scenarios[name].starting_context.to_dict(serialize_console=False)
                        for name in selected}
    dump(output / 'initial-contexts.json', initial_contexts)
    for name, state in initial_contexts.items():
        restored = ExecutionContext.from_dict(state).to_dict(serialize_console=False)
        if canonical(restored) != canonical(state):
            raise AssertionError('Official context serialization does not round-trip: ' + name)
    trials = []
    orders = list(itertools.permutations(MODES))
    for repeat in (1, 2):
        for i, name in enumerate(selected if repeat == 1 else list(reversed(selected))):
            for arm in orders[(i + 3 * (repeat - 1)) % len(orders)]:
                trials.append({'id': f'r{repeat}-task{selected.index(name)+1}-{arm}',
                    'task': name, 'mode': arm, 'repeat': repeat,
                    'agent_nonce': uuid.uuid4().hex, 'simulator_nonce': uuid.uuid4().hex})
    source_paths = sorted((ROOT / 'experiments/concord_cache_screen_20261029').glob('*.py'))
    source_paths += sorted((ROOT / 'experiments/concord_temporal').glob('*.py'))
    source_paths += [ROOT / 'experiments/concord_view_graph/core.py',
        ROOT / 'experiments/concord_view_graph/backends.py', ROOT / 'agentip/model.py',
        ROOT / 'agentip/config.py', ROOT / 'experiments/concord_migration/transport.py']
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    protocol = {'schema': 'concord-cache-native-screen-v1',
        'frozen_at': datetime.now(timezone.utc).isoformat(), 'model': config.model,
        'enable_thinking': False, 'temperature': 0, 'max_output_tokens': 2048,
        'token_guard': 2000000, 'max_requests': 1200, 'max_requests_per_trial': 96,
        'trials': trials, 'tasks': selected, 'repeats': 2, 'upstream': upstream,
        'initial_context_hashes': {name: initial_hash(scenarios[name]) for name in selected},
        'initial_context_file_hash': sha(output / 'initial-contexts.json'),
        'initial_world': 'Exact official preparation-time contexts restored using official from_dict, including timestamps. Native current-time tool remains unchanged and runs at wall clock time.',
        'source_hashes': hashes, 'config_hash': sha(ROOT / 'config.local.toml'),
        'calibration_hash': sha(calibration), 'common_guidance': GUIDANCE,
        'baseline': 'Official Concord plus the common complete-query ToolSandbox adapter, not an unadapted native Concord benchmark. Unmodified runtime stock validate/render strategy, plus stable immutable-history/fresh-current strong composition.',
        'candidate': 'Persistent append-only complete query updates, deduplicated by query, validated by official fresh reads. Layout plus deduplication; not a new query evaluator.',
        'cost': 'Every agent and official user-simulator request, full input+output including cache hits, repair messages, repeated reads, initialization, local maintenance and official grading are recorded. No shared prefix, paid artificial warmup or extra summary.',
        'cache': 'Unique initial agent and simulator namespaces per arm; empirical calibration only, not guaranteed provider isolation. No provider controls or TTFT.',
        'scope': 'Five previously unrun primary ToolSandbox configurations; some share families. Natural task changes and original limits, no forced update or extra turn. Exploratory screen.',
        'gate': 'For further investment: candidate official similarity not below either paired baseline, no extra tool errors, uncached input at least10% below strong control in each repeat, total tokens no more than5% above either control. Small sample cannot establish statistical noninferiority.',
        'stop': 'Transport/accounting/projection error stops the batch. A confirmed official tool error stops that trial immediately without model retry; the original grader evaluates the partial state and all cost remains, then other independent trials continue. No task substitution or model switch.',
        'prior_failed_batch': {'path': 'runs/concord-cache-native-20261029-v3',
            'requests': 4, 'tokens': 4812, 'reason': 'Stock baseline requested message send while cellular service was disabled, before any repair intervention. Prior whole-batch stop preserved; new protocol treats tool error as a terminal trial outcome, never as zero-cost or successful.'},
        'no_leakage': 'Projector receives only public history and supported public relation snapshots; no scenario, evaluator, gold or hidden simulator instructions. Original hidden simulator prompts remain in simulator only.'}
    dump(output / 'protocol.json', protocol)
    for name in hashes:
        target = output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    print(json.dumps({'status': 'prepared', 'tasks': selected, 'trials': len(trials),
                      'model': config.model, 'output': str(output)}), flush=True)


class Transport:
    def __init__(self, config, directory, budget, protocol, frozen, simulator_nonce):
        self.config, self.directory, self.budget = config, directory, budget
        self.protocol, self.frozen, self.simulator_nonce = protocol, frozen, simulator_nonce
        self.opener = build_opener(NoRedirect())
        self.calls = 0

    def complete(self, role, messages, tools):
        self.frozen()
        if self.budget['failed']:
            raise RuntimeError('Earlier request failed; no further calls allowed')
        if self.budget['attempts'] >= self.protocol['max_requests'] or self.calls >= self.protocol['max_requests_per_trial']:
            raise RuntimeError('Frozen request limit reached')
        messages = copy.deepcopy(messages)
        if role == 'user_simulator':
            if messages[0]['role'] != 'system':
                raise ValueError('Original simulator system message missing')
            messages[0]['content'] = ('[Opaque cache-screen simulator session: ' + self.simulator_nonce
                                      + ']\n' + messages[0]['content'])
        payload = {'model': self.config.model, 'messages': messages, 'stream': False,
                   'temperature': 0, 'max_tokens': self.protocol['max_output_tokens'],
                   'enable_thinking': False, 'parallel_tool_calls': False}
        if tools is not NOT_GIVEN:
            payload['tools'] = list(tools)
        data = canonical(payload)
        if self.config.api_key.encode() in data:
            raise ValueError('Credential in payload')
        if self.budget['used'] + len(data) + self.protocol['max_output_tokens'] > self.protocol['token_guard']:
            raise RuntimeError('Frozen token guard reached')
        self.calls += 1
        self.budget['attempts'] += 1
        dump(self.directory.parent.parent / 'usage.json', self.budget)
        event = {'role': role, 'request': payload, 'payload_sha256': hashlib.sha256(data).hexdigest(),
                 'request_number': self.budget['attempts'], 'trial_request_number': self.calls,
                 'started_at': datetime.now(timezone.utc).isoformat()}
        with (self.directory / 'requests.jsonl').open('ab') as handle:
            handle.write(canonical(event) + b'\n')
        started = time.monotonic()
        try:
            req = Request(self.config.base_url.rstrip('/') + '/chat/completions', data=data,
                          headers={'Content-Type': 'application/json',
                                   'Authorization': 'Bearer ' + self.config.api_key}, method='POST')
            with self.opener.open(req, timeout=self.config.timeout_seconds) as response:
                raw = response.read()
            event['response_raw_sha256'] = hashlib.sha256(raw).hexdigest()
            event['raw_response'] = raw.decode('utf-8')
            if self.config.api_key in event['raw_response']:
                raise ValueError('Credential in response')
            body = json.loads(raw)
            event['response'] = body
            self.budget['responses'] += 1
            cached = strict_usage(body.get('usage'))
            usage = body['usage']
            self.budget['used'] += usage['total_tokens']
            self.budget['cached_tokens'] += cached
            assistant_message(body)
            completion = ChatCompletion.model_validate(body)
            if len(completion.choices) != 1 or completion.choices[0].finish_reason not in ('stop', 'tool_calls'):
                raise ValueError('Incomplete model response')
            return completion
        except Exception as error:
            self.budget['failed'] = True
            if isinstance(error, HTTPError):
                event['error'] = self.config.redact('HTTP ' + str(error.code) + ': ' + error.read().decode(errors='replace'))
            else:
                event['error'] = self.config.redact(type(error).__name__ + ': ' + str(error))
            raise RuntimeError(event['error']) from None
        finally:
            event['seconds'] = time.monotonic() - started
            with (self.directory / 'events.jsonl').open('a') as handle:
                handle.write(self.config.redact(json.dumps(event, ensure_ascii=False)) + '\n')
            dump(self.directory.parent.parent / 'usage.json', self.budget)


class OfficialToolFailure(RuntimeError):
    """Terminal benchmark task outcome, distinct from infrastructure errors."""


class ImmediateErrorEnvironment(original.AuditedExecutionEnvironment):
    def respond(self, ending_index=None):
        super().respond(ending_index=ending_index)
        if self.audit and self.audit[-1]['selected_group_failed']:
            raise OfficialToolFailure('Official tool execution failed; no further model request allowed in this trial')


def extended_usage(directory):
    result = original.usage_summary(directory)
    events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
    for role, row in result['by_role'].items():
        selected = [event for event in events if event['role'] == role]
        row['cached_tokens'] = sum(strict_usage(event['response']['usage']) for event in selected)
        row['uncached_prompt_tokens'] = row['prompt_tokens'] - row['cached_tokens']
        row['response_seconds'] = sum(event['seconds'] for event in selected)
    for key in ('cached_tokens', 'uncached_prompt_tokens', 'response_seconds'):
        result[key] = sum(row[key] for row in result['by_role'].values())
    return result


def live(output):
    protocol = json.loads((output / 'protocol.json').read_text())
    config = replace(load_config(), enable_thinking=False)
    scenarios = contexts()
    if sha(output / 'initial-contexts.json') != protocol['initial_context_file_hash']:
        raise RuntimeError('Frozen initial contexts changed')
    initial_contexts = json.loads((output / 'initial-contexts.json').read_text())
    for name in protocol['tasks']:
        scenarios[name].starting_context = ExecutionContext.from_dict(initial_contexts[name])
    def frozen():
        if json.loads((output / 'protocol.json').read_text()) != protocol:
            raise RuntimeError('Frozen protocol changed')
        for name, digest in protocol['source_hashes'].items():
            if sha(ROOT / name) != digest:
                raise RuntimeError('Frozen source changed: ' + name)
        if sha(ROOT / 'config.local.toml') != protocol['config_hash']:
            raise RuntimeError('Model configuration changed')
        if config.model != protocol['model']:
            raise RuntimeError('Model changed')
    frozen()
    if original.verify_upstream() != protocol['upstream']:
        raise RuntimeError('Upstream identity changed')
    for name, digest in protocol['initial_context_hashes'].items():
        if initial_hash(scenarios[name]) != digest:
            raise RuntimeError('Original initial context changed: ' + name)
    if (output / 'usage.json').exists():
        raise FileExistsError('Existing live ledger cannot be overwritten or resumed')
    budget = {'used': 0, 'attempts': 0, 'responses': 0, 'cached_tokens': 0, 'failed': False}
    records = []
    dump(output / 'usage.json', budget)
    try:
        for trial in protocol['trials']:
            directory = output / 'trials' / trial['id']
            directory.mkdir(parents=True, exist_ok=False)
            started = time.monotonic()
            scenario = copy.deepcopy(scenarios[trial['task']])
            calls = {}
            projector = CacheRepairProjection(directory / 'queries', trial['mode'], trial['agent_nonce'])
            transport = Transport(config, directory, budget, protocol, frozen, trial['simulator_nonce'])
            environment = ImmediateErrorEnvironment(projector, calls)
            record = {**trial}
            try:
                outcome = scenario.play_and_evaluate(roles={
                    original.RoleType.AGENT: original.Agent(transport, projector, calls),
                    original.RoleType.USER: original.User(transport),
                    original.RoleType.EXECUTION_ENVIRONMENT: environment},
                    output_directory=directory, scenario_name=trial['task'])
                record.update(original.summarize(directory, scenario, outcome), status='completed')
                record['usage'] = extended_usage(directory)
                if record['tool_errors']:
                    raise AssertionError('Official tool error escaped immediate stop')
            except OfficialToolFailure as error:
                # The original evaluator explicitly supports exceptional terminal
                # states. Do not manufacture a score or retry a failed action.
                context = original.get_current_context()
                evaluation = scenario.evaluation.evaluate(execution_context=context,
                                                           max_turn_count=scenario.max_messages)
                outcome = ScenarioResult(ending_context=context, evaluation_result=evaluation)
                record.update(original.summarize(directory, scenario, outcome), status='tool_error',
                              error=str(error), no_retry=True)
                record['usage'] = extended_usage(directory)
            except Exception as error:
                record.update(status='error', error=config.redact(type(error).__name__ + ': ' + str(error)))
                budget['failed'] = True
                raise
            finally:
                record['seconds_including_setup_and_evaluation'] = time.monotonic() - started
                record['projection'] = projector.report()
                record['execution'] = {'counters': dict(environment.counters), 'groups': environment.audit}
                dump(directory / 'result.json', record)
                records.append(record)
                dump(output / 'results.json', records)
                dump(output / 'usage.json', budget)
            print(json.dumps({'trial': trial['id'], 'similarity': record['official_evaluation']['similarity'],
                'total_tokens': record['usage']['total_tokens'],
                'uncached_prompt_tokens': record['usage']['uncached_prompt_tokens'],
                'query_updates': projector.counters['appended_query_updates']}), flush=True)
        frozen()
        if original.verify_upstream() != protocol['upstream']:
            raise RuntimeError('Official sources changed')
        if sum(row['usage']['total_tokens'] for row in records) != budget['used'] or budget['attempts'] != budget['responses']:
            raise ValueError('Complete lifecycle ledger mismatch')
        arms = {}
        for arm in MODES:
            selected = [row for row in records if row['mode'] == arm]
            arms[arm] = {'trials': len(selected),
                'mean_official_similarity': sum(row['official_evaluation']['similarity'] for row in selected) / len(selected),
                'full_score_count': sum(row['official_evaluation']['similarity'] == 1 for row in selected),
                'ended_count': sum(row['conversation_ended'] for row in selected),
                'tool_error_trials': sum(row['status'] == 'tool_error' for row in selected),
                **{key: sum(row['usage'][key] for row in selected) for key in
                   ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens',
                    'uncached_prompt_tokens', 'model_calls', 'response_seconds')},
                'seconds_including_setup_and_evaluation': sum(row['seconds_including_setup_and_evaluation'] for row in selected)}
        dump(output / 'summary.json', {'status': 'completed', 'arms': arms,
            'actual_tokens': budget['used'], 'actual_requests': budget['attempts'],
            'calibration_tokens_separate': 32045, 'billing_reconciled': True,
            'accuracy_noninferiority_proven': False, 'intrinsic_decoding_speed_measured': False})
        print(json.dumps({'status': 'completed', 'arms': arms, 'actual_tokens': budget['used']}), flush=True)
    except Exception as error:
        dump(output / 'failure.json', {'status': 'failed', 'completed_records': len(records),
            'error': config.redact(type(error).__name__ + ': ' + str(error)), 'usage': budget})
        raise RuntimeError(config.redact(str(error))) from None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    (live if args.live else prepare)(args.output.resolve())
