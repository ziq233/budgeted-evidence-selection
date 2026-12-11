"""Official Concord vs one additive shared-evidence projection; no new task loop."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

# Import the already-approved official-source adapter, with its same strict
# transport and common tool-contract clarification. Never modify its sources.
from experiments.concord_migration_contract import pilot as base
from experiments.concord_migration.transport import Budget, StrictProvider, canonical, _parse_message
from agentip.config import load_config
from qa_agent import loop
from qa_agent.context_messages import block_context_messages as OFFICIAL_PROJECT
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall
from .projection import NativeProjection, MIN_BYTES, GUIDE

ROOT, UPSTREAM, BENCH = base.ROOT, base.UPSTREAM, base.BENCH
OLD = ROOT/'runs/concord-migration-contract-20261013'
TASKS = ('hotpotqa-01', 'hotpotqa-02', 'hotpotqa-03', 'hotpotqa-04')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle: handle.write(canonical(value)+b'\n')


def append(path, value):
    with path.open('ab') as handle: handle.write(canonical(value)+b'\n')


def replay_old(output):
    """Off-policy prompt reconstruction only; absolutely no new accuracy claim."""
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for task in TASKS[:2]:
        folder = output/task; folder.mkdir()
        historical = OLD/'trials'/(task+'--block_context')
        requests = [json.loads(s) for s in (historical/'requests.jsonl').read_text().splitlines()]
        responses = [json.loads(s) for s in (historical/'responses.jsonl').read_text().splitlines()]
        work = folder/'workspace'; shutil.copytree(OLD/'fixtures'/task/'pristine', work)
        bundle = base.load_hotpot_instance(work)
        race = base.RaceController(base.load_race_patches(BENCH/'patch_candidate_augmented.json', task), delay_steps=0)
        race.apply_a_side_mutations(bundle.runtime)
        records = []
        hook = NativeProjection(OFFICIAL_PROJECT, 'tree', records.append)
        class Replay:
            cursor = 0
            def chat(self, messages, tools):
                original = requests[self.cursor]['payload']
                if hook.last_stock != original['messages'] or tools != original['tools']:
                    raise AssertionError('Replayed official input differs from historical wire request')
                body = responses[self.cursor]['response']
                calls, content, finish = _parse_message(body, tools)
                self.cursor += 1
                return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
                    finish_reason=finish, usage=TokenUsage(body['usage']['prompt_tokens'],
                    body['usage']['completion_tokens'], body['usage']['total_tokens']))
        provider = Replay()
        if loop.block_context_messages is not OFFICIAL_PROJECT:
            raise RuntimeError('Unexpected existing official projection hook')
        loop.block_context_messages = hook
        try:
            result = base.run_instance(bundle, provider, policy='block_context', max_events=30, race_controller=race)
        finally:
            loop.block_context_messages = OFFICIAL_PROJECT
        assert provider.cursor == len(requests) == len(records)
        assert base.tree_hashes(work) == base.read(OLD/'protocol.json')['prepared_tasks'][task]['pristine_hashes']
        save(folder/'projection-replay.json', records)
        report = {'task': task, 'requests_replayed': provider.cursor,
            'original_messages_exact': True, 'projection_reversible': True,
            'flat_identical': True, 'active_requests': sum(r['statistics']['active'] for r in records),
            'stock_message_bytes': sum(r['statistics']['stock_bytes'] for r in records),
            'projected_message_bytes': sum(r['statistics']['projected_bytes'] for r in records),
            'model_requests': 0, 'meaning': 'Off-policy original response replay; byte sizes are not measured tokens or live accuracy'}
        reports.append(report)
    save(output/'summary.json', reports)
    print(json.dumps(reports), flush=True)


def prepare(output):
    config = load_config(); config.require_model()
    commit, official_hashes = base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    prepared = {}
    for task in TASKS:
        fixture = output/'fixtures'/task
        bundle = base.load_pioneer_instance(task, bench_root=BENCH,
            pioneer_path=BENCH/'pioneer_augmented.json', cache_dir=output/'preparation'/task,
            opaque_doc_ids=True, max_grep_per_event=None, max_tool_calls_per_event=1)
        shutil.copytree(bundle.instance_root, fixture/'pristine')
        race = base.RaceController(base.load_race_patches(BENCH/'patch_candidate_augmented.json', task), delay_steps=0)
        receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
        if any(r['status'] not in ('mutated', 'superseded') for r in receipts):
            raise ValueError('Unexpected original patch application status')
        shutil.copytree(bundle.instance_root, fixture/'mutated')
        prepared[task] = {'question': bundle.question, 'gold_answer': bundle.gold_answer,
            'a_side_receipts': receipts, 'generation_after_a_side': race.generation,
            'pristine_hashes': base.tree_hashes(fixture/'pristine'),
            'mutated_hashes': base.tree_hashes(fixture/'mutated')}
    sources = list(Path(__file__).parent.glob('*.py')) + [
        ROOT/'experiments/concord_migration_contract/pilot.py',
        ROOT/'experiments/concord_migration/transport.py', ROOT/'agentip/config.py', ROOT/'agentip/model.py',
        base.REPRO/'source-manifest.json', base.REPRO/'applied-tool-contract.patch']
    trials = [{'task': task, 'mode': mode, 'id': task+'--'+mode}
              for i,task in enumerate(TASKS) for mode in (('stock','tree') if i%2==0 else ('tree','stock'))]
    protocol = {'schema': 'official-concord-shared-evidence-tree-v1',
        'primary': 'Official Concord block_context vs same official agent with only its projection hook extended',
        'tasks': TASKS, 'trials': trials, 'model': config.model, 'base_url': config.base_url,
        'budget_guard': 160000, 'max_requests': 120, 'max_requests_per_trial': 40,
        'max_response_tokens': 1200, 'max_events': 30, 'race_delay_steps': 0,
        'task_selection': 'Original pioneer IDs 01-04, no invented query, no added repeated reads; 01-02 previously explored, 03-04 new in this native pilot',
        'only_behavior_change': 'Exact source/version-scoped shared evidence references in model-visible projection; candidate guide overhead counted',
        'byte_cut_rule': {'minimum_node_bytes': MIN_BYTES, 'guide': GUIDE,
            'rule': 'Select repeated largest subtrees, retain official representation unless total serialized bytes decrease'},
        'invariants': ['Original tools and loop', 'Original race and grading',
            'All original evidence exactly reconstructible from model-visible text',
            'No goal/answer/keyword/manual source filtering', 'No LLM summarization',
            'No automatic retries or model changes', 'Original raw history preserved'],
        'flat_control': 'Same chunk boundaries/selection using flat span directory; every payload compared exactly offline, not independent accuracy replication',
        'cost_metrics': ['all input+output tokens', 'cached/uncached input', 'calls', 'correctness', 'projection bytes'],
        'upstream_commit': commit, 'adapted_upstream_hashes': official_hashes,
        'prepared_tasks': prepared, 'fixture_hashes': base.tree_hashes(output/'fixtures'),
        'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in sources},
        'config_sha256': base.sha(ROOT/'config.local.toml')}
    save(output/'protocol.json', protocol)
    for name, expected in protocol['source_hashes'].items():
        target = output/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        data = (ROOT/name).read_bytes(); assert hashlib.sha256(data).hexdigest() == expected
        with target.open('xb') as handle: handle.write(data)
    print(json.dumps({'status':'prepared','original_tasks':len(TASKS),'trials':len(trials),
        'model':config.model,'token_guard':protocol['budget_guard']}), flush=True)


def check(output, protocol):
    if base.read(output/'protocol.json') != protocol: raise ValueError('Frozen protocol changed')
    if base.sha(ROOT/'config.local.toml') != protocol['config_sha256']: raise ValueError('Configuration changed')
    for name, expected in protocol['source_hashes'].items():
        if base.sha(ROOT/name) != expected: raise ValueError('Frozen extension source changed: '+name)
    for name, expected in protocol['adapted_upstream_hashes'].items():
        if base.sha(UPSTREAM/name) != expected: raise ValueError('Official source changed: '+name)
    base.check_hashes(output/'fixtures', protocol['fixture_hashes'])


def live(output):
    protocol = base.read(output/'protocol.json'); check(output, protocol)
    config = load_config()
    budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    completed = []
    trial = None
    try:
        for trial in protocol['trials']:
            check(output, protocol)
            folder = output/'trials'/trial['id']; folder.mkdir(parents=True, exist_ok=False)
            expected = protocol['prepared_tasks'][trial['task']]
            work = folder/'workspace'; shutil.copytree(output/'fixtures'/trial['task']/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            assert bundle.question == expected['question'] and bundle.gold_answer == expected['gold_answer']
            race = base.RaceController(base.load_race_patches(BENCH/'patch_candidate_augmented.json', trial['task']), delay_steps=0)
            receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
            if canonical(receipts) != canonical(expected['a_side_receipts']):
                raise ValueError('Original race receipts differ from frozen fixture')
            if race.generation != expected['generation_after_a_side']:
                raise ValueError('Original race generation differs from frozen fixture')
            base.check_hashes(work, expected['mutated_hashes'])
            latch = base.StopOnToolError(bundle.registry); bundle.registry = latch
            def before_request():
                latch.check(); check(output, protocol)
            provider = StrictProvider(config, protocol, folder, budget, before_request)
            records = []
            def record(value):
                records.append(value); append(folder/'projection.jsonl', value)
            hook = NativeProjection(OFFICIAL_PROJECT, trial['mode'], record)
            if loop.block_context_messages is not OFFICIAL_PROJECT:
                raise RuntimeError('Unexpected existing projection hook')
            loop.block_context_messages = hook
            started = time.perf_counter()
            try:
                result = base.run_instance(bundle, provider, policy='block_context',
                    max_events=protocol['max_events'], race_controller=race)
            finally:
                loop.block_context_messages = OFFICIAL_PROJECT
            trace = base.result_to_dict(result, bundle)
            save(folder/'trace.json', trace); save(folder/'raw-messages.json', result.messages)
            final_hashes = base.tree_hashes(work)
            metrics = {**trial, 'answer': result.final_answer, 'gold': bundle.gold_answer,
                'exact_match': base.exact_match(result.final_answer, bundle.gold_answer),
                'token_f1': base.token_f1(result.final_answer, bundle.gold_answer),
                'stop_reason': result.stop_reason, 'requests': provider.responses,
                'event_count': result.event_count, 'tool_call_count': result.tool_call_count,
                'resend_answer_count': result.resend_answer_count,
                'prompt_tokens': provider.prompt_tokens, 'completion_tokens': provider.completion_tokens,
                'total_tokens': provider.total_tokens, 'cached_tokens': provider.cached_tokens,
                'uncached_prompt_tokens': provider.prompt_tokens-provider.cached_tokens,
                'race_applied': race.applied, 'final_workspace_equals_pristine': final_hashes == expected['pristine_hashes'],
                'active_sharing_requests': sum(r['statistics']['active'] for r in records),
                'stock_message_bytes': sum(r['statistics']['stock_bytes'] for r in records),
                'tree_message_bytes': sum(r['statistics']['projected_bytes'] for r in records),
                'elapsed_seconds': time.perf_counter()-started,
                'all_flat_projections_identical': all(r['flat_same_projection'] for r in records)}
            save(folder/'metrics.json', metrics)
            latch.check()
            if asdict(provider.usage) != asdict(result.token_usage) or provider.responses != result.llm_call_count:
                raise ValueError('Official loop accounting does not reconcile')
            if provider.responses != len(records): raise ValueError('Projection/request count mismatch')
            if result.stop_reason != 'answer': raise ValueError('Official agent did not finish with answer')
            if not race.applied or not metrics['final_workspace_equals_pristine']:
                raise ValueError('Original race did not restore workspace')
            completed.append(metrics)
            print(json.dumps(metrics), flush=True)
        check(output, protocol)
        arms = {mode: {key:sum(r[key] for r in completed if r['mode']==mode)
                      for key in ['exact_match','requests','prompt_tokens','completion_tokens','total_tokens',
                                  'cached_tokens','uncached_prompt_tokens','event_count','tool_call_count']}
                for mode in ('stock','tree')}
        save(output/'summary.json', {'status':'completed','trials':completed,'arms':arms,
            'usage':base.read(output/'usage.json')})
        print(json.dumps({'status':'completed','arms':arms}), flush=True)
    except Exception as exc:
        reason = config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed: budget.stop(reason)
        save(output/'failure.json', {'status':'stopped_no_retry','failure':reason,'trial':trial,'completed':completed})
        raise RuntimeError(reason) from None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['replay','prepare','live'])
    parser.add_argument('--output', type=Path, required=True); args=parser.parse_args()
    {'replay':replay_old,'prepare':prepare,'live':live}[args.command](args.output.resolve())
