"""Bounded live pilot on unchanged official ToolSandbox multi-user tasks.

Three paid policies; a strong existing-Concord dual policy is checked byte for
byte in shadow on every temporal projection, not counted as independent trials.
No added turns, summaries, retry, substitute model, or grader-derived prompt.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import attrs
from openai import NOT_GIVEN
from openai.types.chat import ChatCompletion
import polars as pl

from agentip.config import load_config
from agentip.model import NoRedirect, assistant_message
from .projection import CONCORD, MODES, ROOT, TemporalProjection
from .execution import AuditedExecutionEnvironment
from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType, get_current_context
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
from tool_sandbox.roles.openai_api_user import OpenAIAPIUser
from tool_sandbox.scenarios.multiple_user_turn_scenarios import named_multiple_user_turn_scenarios

SCENARIOS = ('update_contact_relationship_with_relationship_twice_multiple_user_turn',
             'modify_contact_with_message_recency_multiple_user_turn')
UPSTREAM = ROOT / 'reproductions/toolsandbox/upstream'


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_upstream():
    manifest = json.loads((CONCORD.parent / 'source-manifest.json').read_text())
    verified = {}
    for name, meta in manifest['files'].items():
        if name.startswith('src/block_context/') and name.endswith('.py'):
            digest = sha(CONCORD / name)
            if digest != meta['sha256']:
                raise ValueError('Official Concord runtime changed: ' + name)
            verified[name] = digest
    if not verified:
        raise ValueError('Missing official runtime manifest')
    status = subprocess.check_output(['git', '-C', str(UPSTREAM), 'status', '--porcelain'], text=True)
    if status.strip():
        raise ValueError('ToolSandbox upstream checkout has local changes')
    commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != 'c8571d7854316d2e1c5f288e59fe1e34e53f6dd1':
        raise ValueError('Unexpected ToolSandbox revision')
    return {'concord_commit': manifest['commit'], 'concord_runtime_files': verified,
            'toolsandbox_commit': commit}


class Transport:
    def __init__(self, config, event_path, budget, max_output_tokens=2048):
        config.require_model()
        self.config, self.event_path, self.budget = config, event_path, budget
        self.opener = build_opener(NoRedirect())
        self.max_output_tokens = max_output_tokens

    def complete(self, role, messages, tools):
        if self.budget['used'] >= self.budget['limit']:
            raise RuntimeError('Pilot token limit reached; no additional request sent')
        payload = {'model': self.config.model, 'messages': messages, 'stream': False,
                   'temperature': 0, 'max_tokens': self.max_output_tokens,
                   'enable_thinking': self.config.enable_thinking,
                   'parallel_tool_calls': False}
        if tools is not NOT_GIVEN:
            payload['tools'] = list(tools)
        event = {'role': role, 'request': payload,
                 'started_at': datetime.now(timezone.utc).isoformat()}
        start = time.monotonic()
        try:
            request = Request(self.config.base_url.rstrip('/') + '/chat/completions',
                data=json.dumps(payload).encode(), method='POST', headers={
                    'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.config.api_key})
            with self.opener.open(request, timeout=120) as response:
                body = json.load(response)
            event['response'] = body
            usage = body.get('usage')
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                if not usage or type(usage.get(key)) is not int or usage[key] < 0:
                    raise ValueError('Provider omitted valid usage: ' + key)
            self.budget['used'] += usage['total_tokens']
            if usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']:
                raise ValueError('Provider usage fields do not sum')
            assistant_message(body)
            completion = ChatCompletion.model_validate(body)
            if len(completion.choices) != 1 or completion.choices[0].finish_reason not in ('stop', 'tool_calls'):
                raise ValueError('Unexpected or truncated model completion')
            return completion
        except HTTPError as error:
            event['error'] = self.config.redact(f'HTTP {error.code}: ' + error.read().decode(errors='replace'))
            raise RuntimeError(event['error']) from None
        except Exception as error:
            event['error'] = self.config.redact(str(error))
            raise
        finally:
            event['seconds'] = time.monotonic() - start
            with self.event_path.open('a') as handle:
                handle.write(self.config.redact(json.dumps(event, ensure_ascii=False)) + '\n')


class Agent(OpenAIAPIAgent):
    def __init__(self, transport, projector, calls):
        self.transport, self.projector, self.calls = transport, projector, calls

    def model_inference(self, openai_messages, openai_tools):
        snapshot = self.projector.adapter.capture(get_current_context())
        projected = self.projector.project(openai_messages, snapshot)
        response = self.transport.complete('agent', projected, openai_tools)
        for call in response.choices[0].message.tool_calls or ():
            if call.id in self.calls:
                raise ValueError('Provider repeated a tool call ID')
            arguments = json.loads(call.function.arguments)
            if not isinstance(arguments, dict):
                raise ValueError('Tool arguments must be a JSON object')
            self.calls[call.id] = (call.function.name, arguments)
        return response


class User(OpenAIAPIUser):
    def __init__(self, transport):
        self.transport = transport

    def model_inference(self, openai_messages, openai_tools):
        return self.transport.complete('user_simulator', openai_messages, openai_tools)


def usage_summary(directory):
    events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    by_role = {role: {**dict.fromkeys(keys, 0), 'calls': 0}
               for role in ('agent', 'user_simulator')}
    for event in events:
        if 'response' not in event or 'usage' not in event['response']:
            raise ValueError('Unknown API usage prevents a complete cost claim')
        usage = event['response']['usage']
        if usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']:
            raise ValueError('Usage ledger mismatch')
        for key in keys:
            by_role[event['role']][key] += usage[key]
        by_role[event['role']]['calls'] += 1
    return {'by_role': by_role, **{key: sum(row[key] for row in by_role.values()) for key in keys},
            'model_calls': len(events)}


def summarize(directory, scenario, outcome):
    context = outcome.ending_context
    rows = context.get_database(DatabaseNamespace.SANDBOX, get_all_history_snapshots=True,
        drop_sandbox_message_index=False).filter(
            pl.col('sandbox_message_index') > scenario.starting_context.max_sandbox_message_index).to_dicts()
    calls = [row for row in rows if row['sender'] == RoleType.AGENT
             and row['recipient'] == RoleType.EXECUTION_ENVIRONMENT]
    errors = [row for row in rows if row['sender'] == RoleType.EXECUTION_ENVIRONMENT
              and row['tool_call_exception']]
    counts = {}
    for call in calls:
        name = call['openai_function_name']
        counts[name] = counts.get(name, 0) + 1
    return {'official_evaluation': attrs.asdict(outcome.evaluation_result),
            'usage': usage_summary(directory), 'new_messages': len(rows),
            'tool_counts': counts, 'tool_errors': len(errors),
            'conversation_ended': not bool(context.get_database(DatabaseNamespace.SANDBOX)['conversation_active'][-1])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--token-budget', type=int, default=400000)
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--max-output-tokens', type=int, default=2048)
    args = parser.parse_args()
    upstream = verify_upstream()
    config = replace(load_config(), enable_thinking=args.thinking)
    config.require_model()
    args.out.mkdir(parents=True, exist_ok=False)
    source_paths = [ROOT / 'experiments/concord_temporal' / name for name in (
        '__init__.py', 'core.py', 'sandbox.py', 'projection.py', 'execution.py', 'pilot.py')] + [
        ROOT / 'experiments/concord_view_graph/core.py', ROOT / 'experiments/concord_view_graph/backends.py',
        ROOT / 'agentip/model.py', ROOT / 'agentip/config.py']
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    for source in source_paths:
        target = args.out / 'source' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    scenarios = named_multiple_user_turn_scenarios(ToolBackend.DEFAULT)
    protocol = {'frozen_at': datetime.now(timezone.utc).isoformat(), **upstream,
        'model': config.model, 'user_model': config.model, 'temperature': 0, 'enable_thinking': config.enable_thinking,
        'max_output_tokens': args.max_output_tokens, 'parallel_tool_calls': False, 'paid_policies': list(MODES),
        'scenarios': list(SCENARIOS), 'repeats': 1, 'token_limit_between_requests': args.token_budget,
        'task_selection': 'Two original multi-user tasks selected for natural changes and historical references; exploratory, not a statistical holdout.',
        'strong_baseline': 'Existing Concord immutable original + fresh read_file current, exact same formatted input checked during temporal_dual; shared calls, not independent samples.',
        'cost_scope': 'All provider input/output for agent and original user simulator, all tool schemas, policies, repeated history and extra reads. Local discovery/evaluation counters reported separately.',
        'no_added_summary_or_turns': True, 'source_sha256': source_hashes,
        'initial_context_sha256': {name: hashlib.sha256(json.dumps(scenarios[name].starting_context.to_dict(
            serialize_console=False), sort_keys=True).encode()).hexdigest() for name in SCENARIOS}}
    dump(args.out / 'protocol.json', protocol)
    budget, results = {'used': 0, 'limit': args.token_budget}, []
    for index, name in enumerate(SCENARIOS):
        order = list(MODES[index:] + MODES[:index])
        for mode in order:
            directory = args.out / f'{index + 1}-{mode}'
            directory.mkdir()
            scenario = copy.deepcopy(scenarios[name])
            calls = {}
            projector = TemporalProjection(directory / 'queries', mode)
            transport = Transport(config, directory / 'events.jsonl', budget, args.max_output_tokens)
            environment = AuditedExecutionEnvironment(projector, calls)
            record = {'scenario': name, 'mode': mode, 'directory': directory.name}
            started = time.monotonic()
            try:
                outcome = scenario.play_and_evaluate(roles={RoleType.AGENT: Agent(transport, projector, calls),
                    RoleType.USER: User(transport), RoleType.EXECUTION_ENVIRONMENT: environment},
                    output_directory=directory, scenario_name=name)
                record.update(summarize(directory, scenario, outcome), status='completed')
            except Exception as error:
                record.update(status='error', error=config.redact(str(error)))
                raise
            finally:
                record['seconds_including_evaluation'] = time.monotonic() - started
                record['projection'] = projector.report()
                record['execution'] = {'counters': dict(environment.counters), 'groups': environment.audit}
                dump(directory / 'result.json', record)
                results.append(record)
                dump(args.out / 'results.json', results)
                dump(args.out / 'usage.json', budget)
            print(json.dumps({'task': index + 1, 'mode': mode,
                'similarity': record['official_evaluation']['similarity'],
                'total_tokens': record['usage']['total_tokens'],
                'changed_observation_exposures': projector.counters['changed_observation_exposures']}), flush=True)
    if any(sha(ROOT / name) != digest for name, digest in source_hashes.items()):
        raise ValueError('Experiment source changed during pilot')
    if sum(row['usage']['total_tokens'] for row in results) != budget['used']:
        raise ValueError('Pilot total usage does not match ledger')
    dump(args.out / 'audit.json', {'source_hashes_unchanged': True, 'upstream_verified_again': verify_upstream(),
                                 'ledger_matches': True, 'total_tokens': budget['used'], 'completed_trials': len(results)})


if __name__ == '__main__':
    main()
