"""Replay all recorded complete-query-refresh trajectories without an API.

The recorded responses are not new model decisions or accuracy measurements.
The audit checks the actual complete native loop, requests, tools, restoration,
answers, workspace and original usage, with an independent query-result oracle.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

from experiments.concord_query_refresh.pilot import BoundaryRestore, prior, base, RacePatch
from experiments.concord_migration.transport import _parse_message, canonical
from qa_agent import loop
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall
from .native import NativeViewRegistry, NativeProjection


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def runtime_sources():
    """Freeze imported runtime dependencies, not concurrently authored probes."""
    paths = set()
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if not path.is_relative_to(prior.ROOT):
            continue
        relative = path.relative_to(prior.ROOT)
        if relative.parts[0] in ('experiments', 'agentip') and path.suffix == '.py':
            paths.add(path)
    return {str(path.relative_to(prior.ROOT)): base.sha(path) for path in sorted(paths)}


def run(parent, output):
    upstream_commit, upstream_sources = base.verify_upstream()
    protocol = base.read(parent/'protocol.json')
    base.check_hashes(parent/'fixtures', protocol['fixture_hashes'])
    trials = [trial for trial in protocol['trials'] if trial['mode'] == 'incremental']
    if len(trials) != 16:
        raise ValueError('Expected all 16 original incremental trajectories')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'model_calls': 0, 'new_paid_tokens': 0,
              'parent': str(parent), 'parent_protocol_sha256': base.sha(parent/'protocol.json'),
              'source_hashes': runtime_sources(), 'upstream_commit': upstream_commit,
              'trials': []}
    prior.save(output/'protocol.json', {key: value for key, value in report.items() if key != 'trials'})
    total_requests = oracle_checks = original_tokens = 0
    discovery = {}
    try:
        for trial in trials:
            for name, expected in report['source_hashes'].items():
                if base.sha(prior.ROOT/name) != expected:
                    raise RuntimeError('Frozen runtime source changed: ' + name)
            original = parent/'trials'/trial['id']
            requests, responses, projections = [lines(original/name)
                for name in ('requests.jsonl', 'responses.jsonl', 'projection.jsonl')]
            metrics = base.read(original/'metrics.json')
            if len(requests) != len(responses) or len(requests) != len(projections):
                raise AssertionError('Historical records have unequal lengths')
            folder = output/'trials'/trial['id']
            work = folder/'workspace'
            shutil.copytree(parent/'fixtures'/trial['task']/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            patches = [RacePatch.from_mapping(row) for row in
                protocol['prepared_tasks'][trial['task']]['patches']] if trial['condition'] == 'restore' else []
            race = BoundaryRestore(patches)
            race.apply_a_side_mutations(bundle.runtime)
            manager = NativeViewRegistry(bundle.registry, bundle.runtime, bundle.adapter, verify_oracle=True)
            latch = base.StopOnToolError(manager)
            bundle.registry = latch
            records = []
            def record(value):
                records.append(value)
                prior.append(folder/'projection.jsonl', value)
            class Replay:
                cursor = 0
                def chat(self, messages, tools):
                    latch.check()
                    i = self.cursor
                    request, response, projection = requests[i], responses[i], projections[i]
                    if request['payload']['messages'] != projection['sent_messages']:
                        raise AssertionError('Historical projection differs from actual wire request')
                    if hashlib.sha256(canonical(request['payload'])).hexdigest() != request['payload_sha256']:
                        raise AssertionError('Historical request hash mismatch')
                    if messages != request['payload']['messages'] or tools != request['payload']['tools']:
                        raise AssertionError(f'Native candidate input differs at request {i+1}')
                    raw = response['raw_response']
                    if hashlib.sha256(raw.encode()).hexdigest() != response['raw_response_sha256']:
                        raise AssertionError('Historical raw response hash mismatch')
                    if json.loads(raw) != response['response']:
                        raise AssertionError('Historical parsed response mismatch')
                    body = response['response']
                    calls, content, finish = _parse_message(body, tools)
                    self.cursor += 1
                    usage = body['usage']
                    return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
                        finish_reason=finish, usage=TokenUsage(usage['prompt_tokens'],
                        usage['completion_tokens'], usage['total_tokens']))
            replay = Replay()
            if loop.block_context_messages is not prior.OFFICIAL_PROJECT:
                raise RuntimeError('Unexpected existing projection hook')
            loop.block_context_messages = NativeProjection(prior.OFFICIAL_PROJECT, manager, record)
            try:
                result = base.run_instance(bundle, replay, policy='block_context',
                    max_events=protocol['max_events'], race_controller=race)
            finally:
                loop.block_context_messages = prior.OFFICIAL_PROJECT
            latch.check()
            if replay.cursor != len(requests) or len(records) != len(requests):
                raise AssertionError('Native replay request count mismatch')
            for attr, key in [('final_answer', 'answer'), ('stop_reason', 'stop_reason'),
                              ('event_count', 'event_count'), ('tool_call_count', 'tool_call_count'),
                              ('resend_answer_count', 'resend_answer_count')]:
                if getattr(result, attr) != metrics[key]:
                    raise AssertionError('Native replay result differs: ' + attr)
            usage = {key: sum(row['response']['usage'][key] for row in responses)
                     for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
            if asdict(result.token_usage) != usage or any(metrics[key] != value for key, value in usage.items()):
                raise AssertionError('Original native usage mismatch')
            base.check_hashes(work, protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
            checked = sum(row['refresh']['oracle_evaluations'] for row in records)
            summary = {**trial, 'requests_replayed': replay.cursor, 'complete_query_oracle_checks': checked,
                'exact_native_messages_and_tools': True, 'original_usage': usage,
                'answer_and_terminal_state_exact': True, 'workspace_exact': True,
                'engine_counters': dict(manager.engine.counters),
                'backend_discovery': dict(manager.backend.counters),
                'oracle_evaluations': manager.oracle.evaluations,
                'source_records': {name: base.sha(original/name) for name in
                    ('requests.jsonl', 'responses.jsonl', 'projection.jsonl', 'metrics.json')}}
            prior.save(folder/'audit.json', summary)
            report['trials'].append(summary)
            total_requests += replay.cursor
            oracle_checks += checked
            original_tokens += usage['total_tokens']
            for key, value in manager.backend.counters.items():
                discovery[key] = discovery.get(key, 0) + value
        for name, expected in report['source_hashes'].items():
            if base.sha(prior.ROOT/name) != expected:
                raise RuntimeError('Frozen runtime source changed before final audit: ' + name)
        if base.verify_upstream() != (upstream_commit, upstream_sources):
            raise RuntimeError('Official source manifest changed')
        if base.sha(parent/'protocol.json') != report['parent_protocol_sha256']:
            raise RuntimeError('Historical protocol changed')
        for trial in report['trials']:
            for name, expected in trial['source_records'].items():
                if base.sha(parent/'trials'/trial['id']/name) != expected:
                    raise RuntimeError('Historical trial record changed')
        report.update(status='passed', native_trials_replayed=len(trials), requests_replayed=total_requests,
            complete_query_oracle_checks=oracle_checks, historical_tokens_verified=original_tokens,
            backend_discovery=discovery, frozen_sources_checked_at_end=True,
            scope='Full native loop with real recorded responses; exact model messages/tools, complete query results, restoration, terminal answer and original usage. No fresh decisions or accuracy claim.',
            interpretation='Equal inputs demonstrate compatibility, not token savings. Snapshot discovery includes extra native boundary checks; independent full-query oracle is audit-only work.')
        prior.save(output/'summary.json', report)
        print(json.dumps({key: value for key, value in report.items() if key not in ('trials', 'source_hashes')}, ensure_ascii=False), flush=True)
    except Exception as exc:
        report.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
        prior.save(output/'failure.json', report)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, default=prior.ROOT/'runs/concord-query-refresh-closed-20261024')
    parser.add_argument('--output', type=Path, default=prior.ROOT/'runs/concord-view-graph-replay-20261026-v2')
    args = parser.parse_args()
    run(args.parent.resolve(), args.output.resolve())
