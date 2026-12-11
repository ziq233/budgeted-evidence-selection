"""Post hoc mechanism control: identical recorded prefix before first restoration.

All four restore tasks selected, never by savings or answer correctness. This
is not a new independent benchmark and cannot rescue a failed primary gate.
"""
import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import shutil

from .pilot import base, prior, ROOT, BoundaryRestore, RacePatch, NativeProjection, FORMAT, MODES
from .views import ViewRegistry, HotpotViews
from experiments.concord_holdout.projection import NativeProjection as FlatProjection
from experiments.concord_migration.transport import Budget, StrictProvider, canonical, _parse_message
from agentip.config import load_config
from qa_agent import loop
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def preflight(parent, output):
    original = base.read(parent/'protocol.json'); prior.check(parent, original)
    output.mkdir(parents=True, exist_ok=False)
    checked = []
    for task in sorted(original['prepared_tasks']):
        old = parent/'trials'/f'{task}--restore--r1--stock'
        requests, responses, projections = rows(old/'requests.jsonl'), rows(old/'responses.jsonl'), rows(old/'projection.jsonl')
        fork = next(i for i, p in enumerate(projections) if p['restored'])
        for mode in MODES:
            work = output/f'{task}--{mode}'/'workspace'
            shutil.copytree(parent/'fixtures'/task/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            race = BoundaryRestore([RacePatch.from_mapping(p) for p in original['prepared_tasks'][task]['patches']])
            race.apply_a_side_mutations(bundle.runtime)
            manager = None
            if mode == 'incremental':
                manager = ViewRegistry(bundle.registry, bundle.runtime, HotpotViews(bundle.adapter))
                bundle.registry = manager
            records = []
            hook = FlatProjection(prior.OFFICIAL_PROJECT, 'flat', records.append) if mode == 'flat' else NativeProjection(manager, records.append, FORMAT)
            class Replay:
                cursor = 0
                def chat(self, messages, tools):
                    i = self.cursor; self.cursor += 1
                    if i < fork or mode == 'stock':
                        assert messages == requests[i]['payload']['messages']
                        assert tools == requests[i]['payload']['tools']
                    body = responses[i]['response']; usage = body['usage']
                    calls, content, finish = _parse_message(body, tools)
                    return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
                        finish_reason=finish, usage=TokenUsage(usage['prompt_tokens'], usage['completion_tokens'], usage['total_tokens']))
            replay = Replay()
            assert loop.block_context_messages is prior.OFFICIAL_PROJECT
            loop.block_context_messages = hook
            try:
                result = base.run_instance(bundle, replay, policy='block_context', max_events=30, race_controller=race)
            finally:
                loop.block_context_messages = prior.OFFICIAL_PROJECT
            assert result.stop_reason == 'answer' and replay.cursor == len(requests)
            prior.save(work.parent/'projections.json', records)
            checked.append({'task': task, 'mode': mode, 'prefix_exact': True, 'fork': fork, 'replayed': replay.cursor})
    prior.save(output/'summary.json', {'status': 'passed', 'rows': checked, 'model_requests': 0})
    print(json.dumps({'status': 'passed', 'trajectories': len(checked), 'model_requests': 0}), flush=True)


def prepare(parent, output):
    original = base.read(parent/'protocol.json'); prior.check(parent, original)
    if base.read(parent/'summary.json')['status'] != 'completed':
        raise ValueError('Primary batch must be complete')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(parent/'fixtures', output/'fixtures')
    forks = {}
    for task in sorted(original['prepared_tasks']):
        folder = parent/'trials'/f'{task}--restore--r1--stock'
        records = rows(folder/'projection.jsonl')
        fork = next(i for i, p in enumerate(records) if p['restored'])
        if fork == 0:
            raise ValueError('Expected nonempty unmodified prefix')
        forks[task] = {'fork': fork, 'parent_trial': str(folder),
            'request_hash': base.sha(folder/'requests.jsonl'), 'response_hash': base.sha(folder/'responses.jsonl')}
    trials = []
    permutations = list(itertools.permutations(MODES))
    for i, task in enumerate(sorted(forks)):
        for mode in permutations[i % 6]:
            trials.append({'task': task, 'condition': 'restore', 'mode': mode, 'repeat': 1,
                           'id': f'{task}--matched--{mode}'})
    protocol = dict(original)
    protocol.update({'schema': 'concord-query-refresh-matched-v1', 'trials': trials,
        'budget_guard': 250000, 'max_requests': 150, 'forks': forks,
        'fixture_hashes': base.tree_hashes(output/'fixtures'), 'parent': str(parent),
        'parent_protocol_sha256': base.sha(parent/'protocol.json'),
        'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in sorted((ROOT/'experiments').rglob('*.py'))},
        'selection': 'Post hoc, all four first-repeat stock restore tasks. Fork immediately before first projection after restoration, regardless of score/saving/exposure.',
        'cost': 'Full task = recorded actual prefix plus new suffix per arm. New billing is suffix only, both reported separately.',
        'interpretation': 'Mechanism controls on already used questions; cannot establish unseen-data superiority or rescue primary gate.'})
    prior.save(output/'protocol.json', protocol)
    print(json.dumps({'prepared': len(trials), 'forks': {t: f['fork'] for t, f in forks.items()}}), flush=True)


def live(output):
    protocol = base.read(output/'protocol.json'); prior.check(output, protocol)
    config = load_config(); budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    completed, trial = [], None
    try:
        for trial in protocol['trials']:
            prior.check(output, protocol)
            f = protocol['forks'][trial['task']]; old = Path(f['parent_trial'])
            assert base.sha(old/'requests.jsonl') == f['request_hash']
            assert base.sha(old/'responses.jsonl') == f['response_hash']
            requests, responses = rows(old/'requests.jsonl'), rows(old/'responses.jsonl')
            folder = output/'trials'/trial['id']; folder.mkdir(parents=True, exist_ok=False)
            work = folder/'workspace'; shutil.copytree(output/'fixtures'/trial['task']/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            race = BoundaryRestore([RacePatch.from_mapping(p) for p in protocol['prepared_tasks'][trial['task']]['patches']])
            race.apply_a_side_mutations(bundle.runtime)
            manager = None
            if trial['mode'] == 'incremental':
                manager = ViewRegistry(bundle.registry, bundle.runtime, HotpotViews(bundle.adapter))
                bundle.registry = manager
            latch = base.StopOnToolError(bundle.registry); bundle.registry = latch
            def before_request():
                latch.check(); prior.check(output, protocol)
            provider = StrictProvider(config, protocol, folder, budget, before_request)
            records = []
            def record(value):
                records.append(value); prior.append(folder/'projection.jsonl', value)
            hook = FlatProjection(prior.OFFICIAL_PROJECT, 'flat', record) if trial['mode'] == 'flat' else NativeProjection(manager, record, FORMAT)
            class Prefix:
                cursor = 0
                def chat(self, messages, tools):
                    i = self.cursor; self.cursor += 1
                    if i >= f['fork']:
                        return provider.chat(messages, tools)
                    assert messages == requests[i]['payload']['messages']
                    assert tools == requests[i]['payload']['tools']
                    body = responses[i]['response']; usage = body['usage']
                    calls, content, finish = _parse_message(body, tools)
                    return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
                        finish_reason=finish, usage=TokenUsage(usage['prompt_tokens'], usage['completion_tokens'], usage['total_tokens']))
            replay = Prefix()
            assert loop.block_context_messages is prior.OFFICIAL_PROJECT
            loop.block_context_messages = hook
            try:
                result = base.run_instance(bundle, replay, policy='block_context', max_events=30, race_controller=race)
            finally:
                loop.block_context_messages = prior.OFFICIAL_PROJECT
            prior.save(folder/'trace.json', base.result_to_dict(result, bundle))
            prefix = {key: sum(r['response']['usage'][key] for r in responses[:f['fork']])
                      for key in ('prompt_tokens','completion_tokens','total_tokens')}
            full = {key: prefix[key]+getattr(provider, key) for key in prefix}
            assert asdict(result.token_usage) == full
            metrics = {**trial, **full, 'requests': replay.cursor, 'prefix_requests': f['fork'],
                'prefix_tokens': prefix['total_tokens'], 'new_tokens': provider.total_tokens,
                'new_requests': provider.responses, 'answer': result.final_answer, 'gold': bundle.gold_answer,
                'exact_match': base.exact_match(result.final_answer, bundle.gold_answer),
                'stop_reason': result.stop_reason, 'prefix_exact': True,
                'fork_prompt': records[f['fork']]['sent_messages'],
                'refresh_evaluations': manager.backend.evaluations if manager else 0}
            prior.save(folder/'metrics.json', metrics)
            latch.check()
            if result.stop_reason != 'answer' or not race.applied:
                raise ValueError('Matched continuation did not complete')
            base.check_hashes(work, protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
            completed.append(metrics)
            print(json.dumps({'completed': len(completed), 'trial': trial['id'], 'em': metrics['exact_match'],
                              'full_tokens': full['total_tokens'], 'new_tokens': provider.total_tokens}), flush=True)
        arms = {mode: {key: sum(m[key] for m in completed if m['mode'] == mode)
                      for key in ('exact_match','total_tokens','prompt_tokens','completion_tokens','new_tokens','requests','new_requests')}
                for mode in MODES}
        exposed = []
        for task in protocol['forks']:
            m = {x['mode']: x for x in completed if x['task'] == task}
            exposed.append({'task': task, 'fork_stock_incremental_same': m['stock']['fork_prompt'] == m['incremental']['fork_prompt']})
        prior.save(output/'summary.json', {'status': 'completed', 'arms': arms, 'trials': completed,
            'fork_exposure': exposed, 'usage': base.read(output/'usage.json')})
        print(json.dumps({'status': 'completed', 'arms': arms, 'fork_exposure': exposed}), flush=True)
    except Exception as exc:
        reason = config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed: budget.stop(reason)
        prior.save(output/'failure.json', {'status': 'stopped_no_retry', 'reason': reason, 'trial': trial})
        raise RuntimeError(reason) from None


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=('prepare','preflight','live'))
    p.add_argument('--parent', type=Path); p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.command in ('prepare', 'preflight'):
        {'prepare': prepare, 'preflight': preflight}[a.command](a.parent.resolve(), a.output.resolve())
    else: live(a.output.resolve())
