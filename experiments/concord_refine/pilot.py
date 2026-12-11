"""Fresh exploratory six-arm comparison with frozen code and full accounting."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

from experiments.concord_query_refresh.pilot import BoundaryRestore, patches_for
from experiments.concord_tree_native import pilot as prior
from experiments.concord_migration.transport import Budget, StrictProvider, canonical, _parse_message
from agentip.config import load_config
from qa_agent import loop
from qa_agent.adapters.hotpot import HotpotAdapter
from qa_agent.race import RacePatch
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall
from .projection import MODES, NativeProjection, FORMAT, BUDGET, UNIT_BYTES, project

ROOT, base, BENCH = prior.ROOT, prior.base, prior.BENCH
save, append, check = prior.save, prior.append, prior.check
OFFICIAL = prior.OFFICIAL_PROJECT
DATA = ROOT/'data/hotpotqa-distractor-public-20261024/validation'
SALT = 'concord-refine-six-arm-20261025-v1'
N = 6


def response(recorded, tools):
    body = recorded['response']; calls, content, finish = _parse_message(body, tools)
    u = body['usage']
    return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
        finish_reason=finish, usage=TokenUsage(u['prompt_tokens'], u['completion_tokens'], u['total_tokens']))


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def preflight(output):
    output.mkdir(parents=True, exist_ok=False)
    base.verify_upstream(); rows = []
    parent = ROOT/'runs/concord-dynamic-new-20261023'
    for task in ('hotpotqa-30', 'hotpotqa-35'):
        old = parent/'trials'/(task+'--r1--stock')
        requests, responses = lines(old/'requests.jsonl'), lines(old/'responses.jsonl')
        for mode in MODES:
            paired = []
            for tag in ('A', 'B'):
                folder = output/(task+'--'+mode+'--'+tag); work = folder/'workspace'
                shutil.copytree(parent/'fixtures'/task/'pristine', work)
                metadata = base.read(work/'task.json')
                canary = 'GRADING_ONLY_'+tag+'_8291046537'
                metadata['answer'] = canary; metadata['supporting_facts'] = [canary]
                (work/'task.json').write_bytes(canonical(metadata))
                bundle = base.load_hotpot_instance(work); bundle.gold_answer = canary
                bundle.metadata = {'answer': canary, 'supporting_facts': [canary]}
                assert bundle.adapter.glob('task.json') == []
                assert bundle.adapter.grep('GRADING_ONLY_') == []
                try:
                    bundle.adapter.read_text('task.json')
                except (ValueError, FileNotFoundError):
                    pass
                else:
                    raise AssertionError('Scoring file accessible to model')
                race = base.RaceController(base.load_race_patches(BENCH/'patch_candidate_augmented.json', task), delay_steps=0)
                race.apply_a_side_mutations(bundle.runtime)
                records = []
                class Replay:
                    cursor = 0
                    def chat(self, messages, tools):
                        expected = requests[self.cursor]['payload']
                        assert records[-1]['stock_messages'] == expected['messages']
                        assert tools == expected['tools']
                        assert canary.encode() not in canonical({'messages': messages, 'tools': tools})
                        result = response(responses[self.cursor], tools); self.cursor += 1
                        return result
                provider = Replay()
                assert loop.block_context_messages is OFFICIAL
                loop.block_context_messages = NativeProjection(OFFICIAL, mode, records.append)
                try:
                    result = base.run_instance(bundle, provider, policy='block_context', max_events=30, race_controller=race)
                finally:
                    loop.block_context_messages = OFFICIAL
                assert provider.cursor == len(requests) == len(records)
                assert result.stop_reason == 'answer'
                paired.append(records)
                save(folder/'projections.json', records)
            assert canonical(paired[0]) == canonical(paired[1])
            rows.append({'task': task, 'mode': mode, 'requests_per_tag': len(requests),
                'stock_input_exact': True, 'canary_absent_and_inputs_identical': True})
    report = {'status': 'passed', 'model_calls': 0, 'rows': rows}
    save(output/'summary.json', report); print(json.dumps(report), flush=True)


def prepare(output):
    config = load_config(); config.require_model()
    commit, official = base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    from datasets import load_from_disk
    dataset = load_from_disk(str(DATA)); assert len(dataset) == 7405
    excluded = {r['benchmark_id'] for r in base.read(BENCH/'pioneer_augmented.json')['hotpotqa']}
    for name in ('concord-query-refresh-fresh-v2-20261024', 'concord-query-refresh-closed-20261024'):
        excluded.update(base.read(ROOT/'runs'/name/'selection.json')['selected_ids'])
    ids = list(dataset['id'])
    selected = sorted((i for i in ids if i not in excluded),
        key=lambda i: hashlib.sha256((SALT+i).encode()).hexdigest())[:N]
    if len(selected) != N: raise ValueError('Insufficient unused questions')
    # Selection is persisted before the chosen questions/labels are opened.
    save(output/'selection.json', {'salt': SALT, 'count': N, 'excluded_ids': sorted(excluded),
        'selected_ids': selected, 'selection_uses_only_id': True})
    prepared, coverage = {}, []
    for number, identifier in enumerate(selected, 1):
        row = dataset[ids.index(identifier)]; task = f'refine-{number:02d}'
        record = {'id': task, 'benchmark_id': identifier, 'question': row['question'],
            'answer': row['answer'], 'type': row['type'], 'level': row['level']}
        adapter = HotpotAdapter.from_pioneer_record(record, DATA, output/'preparation',
            opaque_doc_ids=True, max_grep_per_event=None, max_tool_calls_per_event=1)
        fixture = output/'fixtures'/task
        shutil.copytree(adapter.instance_root, fixture/'pristine')
        bundle = base.load_hotpot_instance(adapter.instance_root)
        patches = patches_for(bundle.instance_root); race = BoundaryRestore(patches)
        receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
        if any(r['status'] != 'mutated' for r in receipts): raise ValueError('Mutation failed')
        shutil.copytree(bundle.instance_root, fixture/'mutated')
        prepared[task] = {'benchmark_id': identifier, 'patches': [asdict(p) for p in patches],
            'pristine_hashes': base.tree_hashes(fixture/'pristine'),
            'mutated_hashes': base.tree_hashes(fixture/'mutated')}
        missing = set(row['supporting_facts']['title'])-set(row['context']['title'])
        coverage.append({'task': task, 'missing_support_documents': len(missing)})
        if missing: raise ValueError('Closed corpus data contract failed; no substitution')
    save(output/'dataset-contract-audit.json', coverage)
    trials = []
    for repeat in (1, 2):
        for i, task in enumerate(sorted(prepared, reverse=repeat == 2)):
            shift = (i+3*(repeat-1)) % len(MODES)
            order = MODES[shift:]+MODES[:shift]
            for mode in order:
                trials.append({'task': task, 'repeat': repeat, 'mode': mode,
                    'id': f'{task}--r{repeat}--{mode}'})
    sources = sorted((ROOT/'experiments').rglob('*.py'))+[ROOT/'agentip/config.py', ROOT/'agentip/model.py']
    protocol = {'schema': 'concord-refine-six-arm-v1', 'trials': trials, 'prepared_tasks': prepared,
        'model': config.model, 'base_url': config.base_url, 'budget_guard': 1200000,
        'max_requests': 800, 'max_requests_per_trial': 40, 'max_response_tokens': 1200, 'max_events': 30,
        'upstream_commit': commit, 'adapted_upstream_hashes': official,
        'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in sources},
        'fixture_hashes': base.tree_hashes(output/'fixtures'), 'config_sha256': base.sha(ROOT/'config.local.toml'),
        'sample': '6 ID-only ranked fresh distractor questions excluding 48 prior IDs; two repeats, six arms, 72 trials. No answer/score/length filtering.',
        'workload': 'Standard HotpotQA distractor closed corpus with uniform first-sentence replacement and restoration before second tool action. Constructed synchronization workload, NOT original ConcordBench.',
        'common_answer_format': FORMAT, 'budget_old_evidence_bytes': BUDGET, 'unit_target_bytes': UNIT_BYTES,
        'arms': {'stock': 'Official Concord with common generic short-answer format',
            'flat': 'Unchanged original whole-block flat demand policy',
            'tree': 'Unchanged original whole-block branch-first policy',
            'span_flat': 'Complete-line groups at most480 bytes unless one indivisible line; initial-question BM25 global selection',
            'span_tree': 'Same leaf units/scores/budget as span_flat; source-scoped branches ranked by mean top3; one leaf per branch per depth',
            'dedup': 'Exact whole-block substrings in later current same-source/version/transform evidence replaced with reconstructible references; only when full wire bytes decrease'},
        'no_leakage': 'Policies receive only actual question/messages/current observations and provenance. No gold/support labels, examples, answer lengths or task-specific terms. Scoring after answer only.',
        'cost': 'All provider prompt+completion, cached input, tool schemas, guides/catalogs/references, retries (none), extra reads and intercepted answers; local selection time separate.',
        'interpretation': 'Exploratory direction screen: prioritize lower total tokens with no paired exact-match losses, examine both repeats and actual mechanism exposure. No statistical noninferiority claim or mandatory10% cutoff.',
        'stop': 'Provider/tool/budget/invariant error stops batch; no retries, task substitution, model switch or hidden fallback',
        'data_provenance': base.read(DATA.parent/'provenance.json')}
    save(output/'protocol.json', protocol)
    for name in protocol['source_hashes']:
        target = output/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle: handle.write((ROOT/name).read_bytes())
    check(output, protocol)
    print(json.dumps({'status': 'prepared', 'independent_tasks': N, 'trials': len(trials),
        'excluded_ids': len(excluded), 'model': config.model, 'budget_guard': protocol['budget_guard']}), flush=True)


def live(output):
    protocol = base.read(output/'protocol.json'); check(output, protocol)
    config = load_config(); budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    completed, trial = [], None
    try:
        for trial in protocol['trials']:
            check(output, protocol)
            folder = output/'trials'/trial['id']; folder.mkdir(parents=True, exist_ok=False)
            expected = protocol['prepared_tasks'][trial['task']]
            work = folder/'workspace'; shutil.copytree(output/'fixtures'/trial['task']/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            race = BoundaryRestore([RacePatch.from_mapping(p) for p in expected['patches']])
            race.apply_a_side_mutations(bundle.runtime); base.check_hashes(work, expected['mutated_hashes'])
            latch = base.StopOnToolError(bundle.registry); bundle.registry = latch
            def before_request():
                latch.check(); check(output, protocol)
            provider = StrictProvider(config, protocol, folder, budget, before_request)
            records = []
            def record(value):
                records.append(value); append(folder/'projection.jsonl', value)
            assert loop.block_context_messages is OFFICIAL
            loop.block_context_messages = NativeProjection(OFFICIAL, trial['mode'], record)
            start = time.perf_counter()
            try:
                result = base.run_instance(bundle, provider, policy='block_context',
                    max_events=protocol['max_events'], race_controller=race)
            finally:
                loop.block_context_messages = OFFICIAL
            save(folder/'trace.json', base.result_to_dict(result, bundle))
            save(folder/'raw-messages.json', result.messages)
            metrics = {**trial, 'answer': result.final_answer, 'gold': bundle.gold_answer,
                'exact_match': base.exact_match(result.final_answer, bundle.gold_answer),
                'token_f1': base.token_f1(result.final_answer, bundle.gold_answer),
                'requests': provider.responses, 'prompt_tokens': provider.prompt_tokens,
                'completion_tokens': provider.completion_tokens, 'total_tokens': provider.total_tokens,
                'cached_tokens': provider.cached_tokens, 'uncached_prompt_tokens': provider.prompt_tokens-provider.cached_tokens,
                'tool_call_count': result.tool_call_count, 'resend_answer_count': result.resend_answer_count,
                'active_requests': sum(r['statistics']['active'] for r in records),
                'span_flat_tree_different_requests': sum(not r['span_flat_tree_same'] for r in records),
                'stop_reason': result.stop_reason, 'elapsed_seconds': time.perf_counter()-start}
            save(folder/'metrics.json', metrics); latch.check()
            if asdict(result.token_usage) != asdict(provider.usage) or provider.responses != len(records):
                raise ValueError('Native accounting mismatch')
            if result.stop_reason != 'answer': raise ValueError('Agent did not finish with answer')
            if not race.applied: raise ValueError('Restoration incomplete')
            base.check_hashes(work, expected['pristine_hashes'])
            completed.append(metrics)
            print(json.dumps({'completed': len(completed), 'of': len(protocol['trials']),
                'trial': trial['id'], 'em': metrics['exact_match'], 'tokens': metrics['total_tokens'],
                'active': metrics['active_requests']}), flush=True)
        keys = ('exact_match', 'requests', 'prompt_tokens', 'completion_tokens', 'total_tokens',
            'cached_tokens', 'uncached_prompt_tokens', 'active_requests', 'span_flat_tree_different_requests')
        arms = {mode: {key: sum(r[key] for r in completed if r['mode'] == mode) for key in keys} for mode in MODES}
        save(output/'summary.json', {'status': 'completed', 'arms': arms, 'trials': completed, 'usage': base.read(output/'usage.json')})
        print(json.dumps({'status': 'completed', 'arms': arms}), flush=True)
    except Exception as exc:
        reason = config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed: budget.stop(reason)
        save(output/'failure.json', {'status': 'stopped_no_retry', 'failure': reason, 'trial': trial, 'completed': completed})
        raise RuntimeError(reason) from None


def audit(output):
    protocol = base.read(output/'protocol.json'); check(output, protocol)
    summary = base.read(output/'summary.json'); sums = dict.fromkeys(('prompt_tokens','completion_tokens','total_tokens','cached_tokens'), 0)
    count = differences = 0; replay_root = output/'audit-replay'; replay_root.mkdir(exist_ok=False)
    for trial in protocol['trials']:
        folder = output/'trials'/trial['id']
        requests, responses, projections = [lines(folder/name) for name in ('requests.jsonl','responses.jsonl','projection.jsonl')]
        metrics = base.read(folder/'metrics.json')
        assert len(requests) == len(responses) == len(projections) == metrics['requests']
        subtotals = dict.fromkeys(sums, 0)
        for req, res, pro in zip(requests, responses, projections, strict=True):
            assert req['payload']['messages'] == pro['sent_messages']
            assert hashlib.sha256(canonical(req['payload'])).hexdigest() == req['payload_sha256']
            parts = {int(k): v for k,v in pro['observation_parts'].items()}
            sent, stats = project(pro['stock_messages'], parts, trial['mode'])
            assert sent == pro['sent_messages'] and canonical(stats) == canonical(pro['statistics'])
            for k in subtotals:
                subtotals[k] += res['response']['usage']['prompt_tokens_details']['cached_tokens'] if k == 'cached_tokens' else res['response']['usage'][k]
            differences += not pro['span_flat_tree_same']; count += 1
        for k in subtotals:
            assert subtotals[k] == metrics[k]; sums[k] += subtotals[k]
        # Native replay checks every query, source mutation and emitted prompt.
        work = replay_root/trial['id']; shutil.copytree(output/'fixtures'/trial['task']/'pristine', work)
        bundle = base.load_hotpot_instance(work)
        race = BoundaryRestore([RacePatch.from_mapping(p) for p in protocol['prepared_tasks'][trial['task']]['patches']])
        race.apply_a_side_mutations(bundle.runtime); records = []
        class Replay:
            cursor = 0
            def chat(self, messages, tools):
                assert messages == requests[self.cursor]['payload']['messages']
                assert tools == requests[self.cursor]['payload']['tools']
                assert canonical(records[-1]) == canonical(projections[self.cursor])
                out = response(responses[self.cursor], tools); self.cursor += 1
                return out
        provider = Replay(); assert loop.block_context_messages is OFFICIAL
        loop.block_context_messages = NativeProjection(OFFICIAL, trial['mode'], records.append)
        try:
            result = base.run_instance(bundle, provider, policy='block_context', max_events=protocol['max_events'], race_controller=race)
        finally:
            loop.block_context_messages = OFFICIAL
        assert provider.cursor == len(requests)
        assert canonical(base.result_to_dict(result, bundle)) == canonical(base.read(folder/'trace.json'))
        base.check_hashes(work, protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
    assert sums['total_tokens'] == summary['usage']['reported_total_tokens']
    assert count == summary['usage']['attempted_requests'] == summary['usage']['responses']
    pairs = {(r['task'],r['repeat'],r['mode']):r for r in summary['trials']}
    losses = {m:[{'task':t,'repeat':r} for (t,r,mode),v in pairs.items() if mode=='stock' and v['exact_match'] and not pairs[t,r,m]['exact_match']] for m in MODES}
    repeats = {r:{m:sum(v['total_tokens'] for v in summary['trials'] if v['repeat']==r and v['mode']==m) for m in MODES} for r in (1,2)}
    report = {'status':'passed', 'model_calls_in_audit':0, 'requests_checked':count,
        'native_trials_replayed':len(protocol['trials']), 'same_history_span_flat_tree_differences':differences,
        'usage':sums, 'paired_exact_match_losses_vs_stock':losses, 'repeat_tokens':repeats}
    save(output/'audit.json',report); print(json.dumps(report),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=('preflight','prepare','live','audit'))
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    globals()[a.command](a.output.resolve())
