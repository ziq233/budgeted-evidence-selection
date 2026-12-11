"""Frozen native Concord / static flat / dynamic retrieval-working-set comparison."""
import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time

from experiments.concord_tree_native import pilot as prior
from experiments.concord_migration.transport import Budget, StrictProvider, canonical, _parse_message
from agentip.config import load_config
from qa_agent import loop
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall
from .projection import NativeProjection, OLD_EVIDENCE_BYTES, GUIDE, FORMAT, formatted

base, ROOT, UPSTREAM, BENCH = prior.base, prior.ROOT, prior.UPSTREAM, prior.BENCH
OFFICIAL_PROJECT = prior.OFFICIAL_PROJECT
save, append, check = prior.save, prior.append, prior.check
TASKS = tuple(f'hotpotqa-{n:02d}' for n in range(25, 41))
MODES = ('stock', 'flat', 'dynamic')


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
            raise ValueError('Unexpected original patch status')
        shutil.copytree(bundle.instance_root, fixture/'mutated')
        prepared[task] = {'question': bundle.question, 'gold_answer': bundle.gold_answer,
            'a_side_receipts': receipts, 'generation_after_a_side': race.generation,
            'pristine_hashes': base.tree_hashes(fixture/'pristine'),
            'mutated_hashes': base.tree_hashes(fixture/'mutated')}
    # Six permutations; repeat two reverses the task order and offsets the arm
    # order. Cache state cannot be reset through this provider API.
    permutations = list(itertools.permutations(MODES))
    trials = []
    for repeat in (1, 2):
        tasks = TASKS if repeat == 1 else tuple(reversed(TASKS))
        for i, task in enumerate(tasks):
            for mode in permutations[(i + 3 * (repeat - 1)) % 6]:
                trials.append({'task': task, 'mode': mode, 'repeat': repeat,
                    'id': f'{task}--r{repeat}--{mode}'})
    sources = sorted(Path(__file__).parent.glob('*.py')) + [
        ROOT/'experiments/concord_holdout/projection.py',
        ROOT/'experiments/concord_demand/projection.py',
        ROOT/'experiments/concord_demand/audit.py',
        ROOT/'experiments/concord_demand/matched.py',
        ROOT/'experiments/concord_demand/pilot.py',
        ROOT/'experiments/concord_demand/test_projection.py',
        ROOT/'experiments/concord_tree_native/pilot.py',
        ROOT/'experiments/concord_tree_native/projection.py',
        ROOT/'experiments/concord_migration_contract/pilot.py',
        ROOT/'experiments/concord_migration/transport.py',
        ROOT/'agentip/config.py', ROOT/'agentip/model.py',
        base.REPRO/'source-manifest.json', base.REPRO/'applied-tool-contract.patch']
    protocol = {'schema': 'concord-dynamic-working-set-v1',
        'primary': 'Official Concord vs unchanged static flat selection vs completed-retrieval working-set selection',
        'tasks': TASKS, 'trials': trials, 'repeats': 2, 'model': config.model, 'base_url': config.base_url,
        'budget_guard': 1500000, 'max_requests': 900, 'family_token_guard': 2000000, 'max_requests_per_trial': 40,
        'max_response_tokens': 1200, 'max_events': 30, 'race_delay_steps': 0,
        'task_selection': 'Consecutive remaining original IDs 25-40 fixed before opening questions/results; prior IDs 01-24 are development only',
        'old_evidence_byte_budget': OLD_EVIDENCE_BYTES, 'guide': GUIDE,
        'common_answer_format': FORMAT,
        'baseline_disclosure': 'Official Concord with the same generic output-format suffix as both candidates; upstream remains unchanged. Not the untouched original-prompt baseline.',
        'no_leakage': 'Projection accepts question/messages and observed blocks only. No gold, supporting facts, aliases, answer-length hints, examples or task-specific policies. Grading remains official and post-run.',
        'planned_matched_controls': {'selection': 'All repeat-1 stock histories with any flat-budget omission; fork immediately before first active projection, independently of answers and savings', 'modes': ['stock','flat','dynamic'], 'repeats': 1, 'cost': 'Charge actual recorded prefix to each full-task comparison, record new suffix spending separately; combined guard 2000000 tokens, controls at most 500000', 'interpretation': 'Predeclared mechanism controls on the same tasks, not new independent tasks'},
        'selection': {'query': 'Flat uses initial question only. Dynamic also uses most recent grep pattern among the last two completed grep/read_file events; never assistant prose, answer calls, gold or supporting facts',
            'candidates': 'Complete valid managed blocks older than latest tool result',
            'lexical_score': 'BM25 k1=1.2 b=0.75, fixed generic stop words; latest-first tie breaking',
            'flat': 'Global descending block score, keep whole blocks that fit remaining budget',
            'dynamic': 'Prioritize exact current source/version scopes of read_file results among last two completed retrieval events, newer access first; within access tier rank by BM25(question)+BM25(most recent grep pattern in window), then newest-first. Greedily retain whole blocks within unchanged 2400-byte budget; no protected overflow',
            'preservation': 'Latest tool result, nonmanaged evidence, non-tool turns, tool IDs and refresh notices unchanged',
            'retrieval': 'Only original grep/read_file; collapsed sources listed per old tool message',
            'scope': 'Action-aware working-set selection; no changed tools, extra model instructions, LLM ranking calls or semantic summaries'},
        'cost': 'All provider input and output on every request, including guide/catalog, tool schemas, repeated reads, race intercepts; cached input also counts. No LLM preprocessing or selector calls.',
        'byte_budget_warning': '2400 UTF-8 bytes limits retained old raw blocks, not tokenizer tokens or total prompt; catalogs and guide are added and fully billed',
        'stop_rule': 'Abort batch on provider/tool/invariant/budget error; no automatic retry, model change or silent recovery',
        'pilot_gate': 'Dynamic must save at least 10% vs stock with positive savings in both repeats and task-cluster bootstrap 95% lower bound above zero, use fewer aggregate tokens than flat, and have no stock/flat-correct dynamic-wrong pairs. Matched controls must also use fewer tokens than stock and flat without accuracy regression, with real flat/dynamic prompt differences. Screening only, not proof of accuracy noninferiority.',
        'cache_warning': 'Interleaved ordering; cache state not isolated, no currency saving claim',
        'upstream_commit': commit, 'adapted_upstream_hashes': official_hashes,
        'prepared_tasks': prepared, 'fixture_hashes': base.tree_hashes(output/'fixtures'),
        'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in sources},
        'config_sha256': base.sha(ROOT/'config.local.toml')}
    save(output/'protocol.json', protocol)
    for name, expected in protocol['source_hashes'].items():
        target = output/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        data = (ROOT/name).read_bytes(); assert hashlib.sha256(data).hexdigest() == expected
        with target.open('xb') as handle: handle.write(data)
    print(json.dumps({'status': 'prepared_no_api', 'tasks': len(TASKS), 'trials': len(trials),
        'model': config.model, 'token_guard': protocol['budget_guard']}), flush=True)


def live(output):
    protocol = base.read(output/'protocol.json'); check(output, protocol)
    config = load_config()
    budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    completed, trial = [], None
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
                raise ValueError('Original race receipts differ from fixture')
            if race.generation != expected['generation_after_a_side']:
                raise ValueError('Original race generation differs')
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
            save(folder/'trace.json', base.result_to_dict(result, bundle))
            save(folder/'raw-messages.json', result.messages)
            metrics = {**trial, 'answer': result.final_answer, 'gold': bundle.gold_answer,
                'exact_match': base.exact_match(result.final_answer, bundle.gold_answer),
                'token_f1': base.token_f1(result.final_answer, bundle.gold_answer),
                'stop_reason': result.stop_reason, 'requests': provider.responses,
                'event_count': result.event_count, 'tool_call_count': result.tool_call_count,
                'resend_answer_count': result.resend_answer_count,
                'prompt_tokens': provider.prompt_tokens, 'completion_tokens': provider.completion_tokens,
                'total_tokens': provider.total_tokens, 'cached_tokens': provider.cached_tokens,
                'uncached_prompt_tokens': provider.prompt_tokens-provider.cached_tokens,
                'race_applied': race.applied,
                'final_workspace_equals_pristine': base.tree_hashes(work) == expected['pristine_hashes'],
                'active_projection_requests': sum(r['statistics']['active'] for r in records),
                'flat_dynamic_different_requests': sum(not r['flat_dynamic_same'] for r in records),
                'stock_message_bytes': sum(r['statistics']['stock_bytes'] for r in records),
                'sent_message_bytes': sum(r['statistics']['projected_bytes'] for r in records),
                'elapsed_seconds': time.perf_counter()-started}
            save(folder/'metrics.json', metrics)
            latch.check()
            if asdict(provider.usage) != asdict(result.token_usage) or provider.responses != result.llm_call_count:
                raise ValueError('Official loop accounting mismatch')
            if provider.responses != len(records): raise ValueError('Projection/request mismatch')
            if result.stop_reason != 'answer': raise ValueError('Official agent did not finish with answer')
            if not race.applied or not metrics['final_workspace_equals_pristine']:
                raise ValueError('Original race did not fully restore workspace')
            completed.append(metrics)
            print(json.dumps({'completed':len(completed),'of':len(protocol['trials']), **metrics}), flush=True)
        check(output, protocol)
        keys = ['exact_match','requests','prompt_tokens','completion_tokens','total_tokens',
                'cached_tokens','uncached_prompt_tokens','event_count','tool_call_count','resend_answer_count']
        arms = {mode: {key:sum(r[key] for r in completed if r['mode']==mode) for key in keys} for mode in MODES}
        save(output/'summary.json', {'status':'completed','trials':completed,'arms':arms,
            'usage':base.read(output/'usage.json')})
        print(json.dumps({'status':'completed','arms':arms}), flush=True)
    except Exception as exc:
        reason = config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed: budget.stop(reason)
        save(output/'failure.json', {'status':'stopped_no_retry','failure':reason,'trial':trial,'completed':completed})
        raise RuntimeError(reason) from None


def preflight(output):
    """Re-run original native tools/races with recorded answers, offline only."""
    base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    old = ROOT/'runs/concord-tree-native-v2-20261023'
    rows = []
    for number in range(1, 5):
        task = f'hotpotqa-{number:02d}'
        old_dir = old/'trials'/(task+'--stock')
        requests = [json.loads(s) for s in (old_dir/'requests.jsonl').read_text().splitlines()]
        responses = [json.loads(s) for s in (old_dir/'responses.jsonl').read_text().splitlines()]
        for mode in MODES:
            work = output/(task+'--'+mode)/'workspace'
            shutil.copytree(old/'fixtures'/task/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            race = base.RaceController(base.load_race_patches(BENCH/'patch_candidate_augmented.json',task),delay_steps=0)
            race.apply_a_side_mutations(bundle.runtime)
            projections = []
            hook = NativeProjection(OFFICIAL_PROJECT, mode, projections.append)
            class Replay:
                cursor = 0
                def chat(self, messages, tools):
                    expected = requests[self.cursor]['payload']
                    assert projections[-1]['official_messages'] == expected['messages']
                    assert tools == expected['tools']
                    if mode == 'stock': assert messages == formatted(expected['messages'])
                    body = responses[self.cursor]['response']
                    calls, content, finish = _parse_message(body, tools)
                    self.cursor += 1
                    return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
                        finish_reason=finish, usage=TokenUsage(body['usage']['prompt_tokens'],
                        body['usage']['completion_tokens'], body['usage']['total_tokens']))
            provider = Replay()
            assert loop.block_context_messages is OFFICIAL_PROJECT
            loop.block_context_messages = hook
            try:
                result = base.run_instance(bundle,provider,policy='block_context',max_events=30,race_controller=race)
            finally:
                loop.block_context_messages = OFFICIAL_PROJECT
            assert provider.cursor == len(requests) == len(projections)
            assert canonical(base.result_to_dict(result,bundle)) == canonical(base.read(old_dir/'trace.json'))
            assert base.tree_hashes(work) == base.read(old/'protocol.json')['prepared_tasks'][task]['pristine_hashes']
            save(work.parent/'projections.json', projections)
            rows.append({'task':task,'mode':mode,'requests_replayed':provider.cursor,
                'stock_exact':True,'active_requests':sum(p['statistics']['active'] for p in projections),
                'flat_dynamic_different_requests':sum(not p['flat_dynamic_same'] for p in projections),
                'stock_message_bytes':sum(p['statistics']['stock_bytes'] for p in projections),
                'sent_message_bytes':sum(p['statistics']['projected_bytes'] for p in projections)})
    save(output/'summary.json', {'status':'passed_offline','model_calls':0,'rows':rows,
        'interpretation':'Recorded actions, not new accuracy or token measurements'})
    print(json.dumps({'status':'passed_offline','model_calls':0,'rows':rows}),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command',choices=['prepare','preflight','live'])
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    {'prepare':prepare,'preflight':preflight,'live':live}[a.command](a.output.resolve())
