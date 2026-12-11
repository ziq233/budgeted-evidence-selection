"""Small fresh-data pilot. Unmodified native loop; explicitly new workload."""
import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time

from .views import HotpotViews, ViewRegistry, NativeProjection, prior
from experiments.concord_holdout.projection import NativeProjection as FlatProjection, FORMAT
from experiments.concord_migration.transport import Budget, StrictProvider, canonical
from agentip.config import load_config
from qa_agent import loop
from qa_agent.race import RacePatch, RaceController
from qa_agent.adapters.hotpot import HotpotAdapter

base, ROOT, BENCH = prior.base, prior.ROOT, prior.BENCH
save, append = prior.save, prior.append
MODES = ('stock', 'flat', 'incremental')
SALT = 'concord-query-refresh-20261024-v1'
N = 4
DATA_ROOT = ROOT/'data/hotpotqa-public-20261024/validation'


class BoundaryRestore(RaceController):
    """Restore all source records before the second tool action, independent of answers.

Native premature-answer interception is retained when the second response is
an answer. This is a constructed synchronization workload, not ConcordBench.
"""
    def before_tool_call(self, tool_name, tool_args, *, adapter, runtime):
        if self._step_index >= 1 and self.has_unrestored_patches():
            self._restore_all_remaining(runtime, boundary='before_tool_call',
                                        reason='fixed_second_action_boundary')

    def after_tool_return(self, tool_name, tool_args, tool_result_text, *, adapter, runtime):
        self._step_index += 1


def patches_for(root):
    patches = []
    for path in sorted((root/'corpus/original').glob('*.json')):
        payload = base.read(path)
        if not payload['sentences']:
            continue
        source = path.relative_to(root).as_posix()
        patches.append(RacePatch(evidence_id='first-sentence-'+path.stem, source_path=source,
            original_text=payload['sentences'][0], mutated_text='Entry pending synchronization.',
            race_trigger='after_read:'+source))
    return patches


def prepare(output):
    config = load_config(); config.require_model()
    commit, official = base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    from datasets import load_from_disk
    dataset = load_from_disk(str(DATA_ROOT))
    excluded = {r['benchmark_id'] for r in base.read(BENCH/'pioneer_augmented.json')['hotpotqa']}
    ids = [str(x) for x in dataset['id']]
    ranked = sorted((i for i in ids if i not in excluded),
                    key=lambda i: hashlib.sha256((SALT+i).encode()).hexdigest())
    selected = ranked[:N]
    if len(selected) != N:
        raise ValueError(f'Need {N} unused questions; available {len(selected)}')
    # Persist selection before accessing selected questions, labels, or context.
    save(output/'selection.json', {'salt': SALT, 'count': N, 'excluded_ids': sorted(excluded),
        'selected_ids': selected, 'population': len(ids), 'selection_uses_only_id': True})
    sources = sorted((ROOT/'experiments').rglob('*.py')) + [ROOT/'agentip/config.py', ROOT/'agentip/model.py']
    prepared = {}
    for number, benchmark_id in enumerate(selected, 1):
        row = dataset[ids.index(benchmark_id)]
        task = f'fresh-{number:02d}'
        record = {'id': task, 'benchmark_id': benchmark_id, 'question': row['question'],
                  'answer': row['answer'], 'type': row['type'], 'level': row['level']}
        adapter = HotpotAdapter.from_pioneer_record(record, DATA_ROOT,
            output/'preparation', opaque_doc_ids=True, max_grep_per_event=None, max_tool_calls_per_event=1)
        fixture = output/'fixtures'/task
        shutil.copytree(adapter.instance_root, fixture/'pristine')
        bundle = base.load_hotpot_instance(adapter.instance_root)
        patches = patches_for(bundle.instance_root)
        race = BoundaryRestore(patches)
        receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
        if any(r['status'] != 'mutated' for r in receipts):
            raise ValueError('Initial uniform mutation failed')
        shutil.copytree(bundle.instance_root, fixture/'mutated')
        prepared[task] = {'benchmark_id': benchmark_id, 'patches': [asdict(p) for p in patches],
            'pristine_hashes': base.tree_hashes(fixture/'pristine'),
            'mutated_hashes': base.tree_hashes(fixture/'mutated')}
    trials = []
    orders = list(itertools.permutations(MODES))
    for repeat in (1, 2):
        tasks = sorted(prepared, reverse=repeat == 2)
        for i, task in enumerate(tasks):
            for j, condition in enumerate(('stable', 'restore') if repeat == 1 else ('restore', 'stable')):
                for mode in orders[(i+j+3*(repeat-1)) % 6]:
                    trials.append({'task': task, 'condition': condition, 'mode': mode, 'repeat': repeat,
                        'id': f'{task}--{condition}--r{repeat}--{mode}'})
    protocol = {'schema': 'concord-query-refresh-v1', 'model': config.model, 'base_url': config.base_url,
        'budget_guard': 900000, 'max_requests': 600, 'max_requests_per_trial': 40,
        'max_response_tokens': 1200, 'max_events': 30, 'trials': trials,
        'upstream_commit': commit, 'adapted_upstream_hashes': official,
        'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in sources},
        'config_sha256': base.sha(ROOT/'config.local.toml'),
        'data_provenance': base.read(DATA_ROOT.parent/'provenance.json'),
        'fixture_hashes': base.tree_hashes(output/'fixtures'), 'prepared_tasks': prepared,
        'common_answer_format': FORMAT,
        'sample': 'Four IDs ranked by frozen SHA256 salt excluding all original40; no answer/support/context filtering; 2 repeats x stable/restore x3 arms=48 trials',
        'new_workload': 'Natural HotpotQA fullwiki questions/top10 documents with synthetic uniform first-sentence unavailability and fixed restoration; NOT original ConcordBench scores or a random real-world drift sample',
        'baseline': 'Official Concord loop/tools/coherence, common previously used generic short-answer suffix; flat is unchanged prior2400-byte policy; only incremental adds complete query views',
        'mutation': 'All nonempty documents first sentence replaced by same pending-synchronization text, independent of question/answer/support; native patch helper and native answer interception retained; restore before second action',
        'refresh': 'Original deterministic read query and complete dependency domain, including negatives. Reexecute affected queries at each prompt; no model selection, answer fields, summaries or hints.',
        'cost': 'All actual API prompt+completion tokens including cached tokens, schemas, notices and retrieval; report refresh evaluations, validation bytes/time separately, no conversion of local bytes to tokens',
        'strong_control': 'Offline evaluate every registered query at every actual incremental projection against that frozen source state and require exact text equality; equal prompts do not give incremental an LLM-token advantage over full replay',
        'gate': 'Screen only: restore aggregate total at least10% below stock, positive in both repeats, no paired stock-correct incremental-wrong; stable total no more than5% above stock; must report flat too. Four independent questions cannot establish noninferiority.',
        'stop': 'Any tool/provider/accounting/invariant error aborts batch without retry or model switch; no task replacement',
        'no_leakage': 'Runtime selector accepts tool name,args,source versions/content only; answers used only after final response for official scoring; no supporting facts retained in task fixtures'}
    save(output/'protocol.json', protocol)
    for name in protocol['source_hashes']:
        target = output/'code_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle: handle.write((ROOT/name).read_bytes())
    print(json.dumps({'status': 'prepared', 'tasks': N, 'trials': len(trials), 'model': config.model,
                      'budget_guard': protocol['budget_guard'], 'selected_ids': selected}), flush=True)


def live(output):
    protocol = base.read(output/'protocol.json'); prior.check(output, protocol)
    config = load_config()
    budget = Budget(output, protocol['budget_guard'], protocol['max_requests'])
    completed, trial = [], None
    try:
        for trial in protocol['trials']:
            prior.check(output, protocol)
            folder = output/'trials'/trial['id']; folder.mkdir(parents=True, exist_ok=False)
            expected = protocol['prepared_tasks'][trial['task']]
            work = folder/'workspace'
            shutil.copytree(output/'fixtures'/trial['task']/'pristine', work)
            bundle = base.load_hotpot_instance(work)
            patches = [RacePatch.from_mapping(p) for p in expected['patches']] if trial['condition'] == 'restore' else []
            race = BoundaryRestore(patches)
            race.apply_a_side_mutations(bundle.runtime)
            base.check_hashes(work, expected['mutated_hashes'] if patches else expected['pristine_hashes'])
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
                value['restored'] = race.applied
                if manager:
                    value['views'] = [{'name': v.name, 'args': v.args, 'signature': v.signature,
                                      'content': v.block.content} for v in manager.views]
                records.append(value); append(folder/'projection.jsonl', value)
            hook = FlatProjection(prior.OFFICIAL_PROJECT, 'flat', record) if trial['mode'] == 'flat' else NativeProjection(manager, record, FORMAT)
            if loop.block_context_messages is not prior.OFFICIAL_PROJECT:
                raise RuntimeError('Unexpected native hook')
            loop.block_context_messages = hook
            started = time.perf_counter()
            try:
                result = base.run_instance(bundle, provider, policy='block_context',
                    max_events=protocol['max_events'], race_controller=race)
            finally:
                loop.block_context_messages = prior.OFFICIAL_PROJECT
            save(folder/'trace.json', base.result_to_dict(result, bundle))
            save(folder/'raw-messages.json', result.messages)
            metrics = {**trial, 'answer': result.final_answer, 'gold': bundle.gold_answer,
                'exact_match': base.exact_match(result.final_answer, bundle.gold_answer),
                'token_f1': base.token_f1(result.final_answer, bundle.gold_answer),
                'requests': provider.responses, 'prompt_tokens': provider.prompt_tokens,
                'completion_tokens': provider.completion_tokens, 'total_tokens': provider.total_tokens,
                'cached_tokens': provider.cached_tokens,
                'uncached_prompt_tokens': provider.prompt_tokens-provider.cached_tokens,
                'event_count': result.event_count, 'resend_answer_count': result.resend_answer_count,
                'tool_call_count': result.tool_call_count,
                'refresh_evaluations': manager.backend.evaluations if manager else 0,
                'refresh_changed_outputs': sum(r['changed_outputs'] for r in manager.refreshes) if manager else 0,
                'validation_file_reads': manager.backend.version_files if manager else 0,
                'validation_bytes': manager.backend.version_bytes if manager else 0,
                'refresh_seconds': sum(r['seconds'] for r in manager.refreshes) if manager else 0,
                'elapsed_seconds': time.perf_counter()-started, 'stop_reason': result.stop_reason}
            save(folder/'metrics.json', metrics)
            latch.check()
            if asdict(result.token_usage) != asdict(provider.usage) or provider.responses != len(records):
                raise ValueError('Native accounting mismatch')
            if result.stop_reason != 'answer':
                raise ValueError('Agent did not finish with answer')
            if not race.applied:
                raise ValueError('Source restoration incomplete')
            base.check_hashes(work, expected['pristine_hashes'])
            completed.append(metrics)
            print(json.dumps({'completed': len(completed), 'of': len(protocol['trials']),
                              'trial': trial['id'], 'em': metrics['exact_match'],
                              'tokens': metrics['total_tokens'], 'refreshes': metrics['refresh_evaluations']}), flush=True)
        keys = ('exact_match', 'requests', 'prompt_tokens', 'completion_tokens', 'total_tokens',
                'cached_tokens', 'uncached_prompt_tokens', 'refresh_evaluations', 'refresh_changed_outputs',
                'validation_file_reads', 'validation_bytes', 'refresh_seconds')
        arms = {condition: {mode: {k: sum(r[k] for r in completed if r['mode'] == mode and r['condition'] == condition)
                                   for k in keys} for mode in MODES} for condition in ('stable', 'restore')}
        save(output/'summary.json', {'status': 'completed', 'arms': arms, 'trials': completed,
                                     'usage': base.read(output/'usage.json')})
        print(json.dumps({'status': 'completed', 'arms': arms}), flush=True)
    except Exception as exc:
        reason = config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed: budget.stop(reason)
        save(output/'failure.json', {'status': 'stopped_no_retry', 'reason': reason, 'trial': trial, 'completed': completed})
        raise RuntimeError(reason) from None


def audit(output):
    protocol = base.read(output/'protocol.json'); prior.check(output, protocol)
    summary = base.read(output/'summary.json')
    comparisons = evaluations = requests_checked = 0
    sums = {k: 0 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens')}
    for trial in protocol['trials']:
        folder = output/'trials'/trial['id']
        req = [json.loads(s) for s in (folder/'requests.jsonl').read_text().splitlines()]
        res = [json.loads(s) for s in (folder/'responses.jsonl').read_text().splitlines()]
        pro = [json.loads(s) for s in (folder/'projection.jsonl').read_text().splitlines()]
        metrics = base.read(folder/'metrics.json')
        assert len(req) == len(res) == len(pro) == metrics['requests']
        subtotals = {k: 0 for k in sums}
        for request, response, projection in zip(req, res, pro, strict=True):
            assert request['payload']['messages'] == projection['sent_messages']
            assert hashlib.sha256(canonical(request['payload'])).hexdigest() == request['payload_sha256']
            usage = response['response']['usage']
            for k in subtotals:
                subtotals[k] += usage['prompt_tokens_details']['cached_tokens'] if k == 'cached_tokens' else usage[k]
            requests_checked += 1
            if trial['mode'] != 'incremental':
                continue
            state = 'pristine' if projection['restored'] else 'mutated'
            adapter = HotpotAdapter(output/'fixtures'/trial['task']/state)
            backend = HotpotViews(adapter)
            snapshot = backend.snapshot()
            unique = set()
            for view in projection['views']:
                assert canonical(backend.dependencies(view['name'], view['args'], snapshot)) == canonical(view['signature'])
                assert backend.evaluate(view['name'], view['args']) == view['content']
                unique.add(canonical([view['name'], view['args']]))
                comparisons += 1
            evaluations += len(unique)
        for k in sums:
            assert subtotals[k] == metrics[k]
            sums[k] += subtotals[k]
    ledger = summary['usage']
    assert sums['total_tokens'] == ledger['reported_total_tokens']
    assert requests_checked == ledger['responses'] == ledger['attempted_requests']
    pairs = {(r['task'], r['condition'], r['repeat'], r['mode']): r for r in summary['trials']}
    losses = []
    for key, row in pairs.items():
        if key[-1] == 'stock' and row['exact_match'] and not pairs[(*key[:-1], 'incremental')]['exact_match']:
            losses.append(key[:-1])
    per_repeat = {}
    for repeat in (1, 2):
        token = {mode: sum(r['total_tokens'] for r in summary['trials'] if r['mode'] == mode and r['condition'] == 'restore' and r['repeat'] == repeat) for mode in MODES}
        per_repeat[str(repeat)] = {**token, 'saving_vs_stock': 1-token['incremental']/token['stock']}
    a = summary['arms']
    saving = 1-a['restore']['incremental']['total_tokens']/a['restore']['stock']['total_tokens']
    stable_ratio = a['stable']['incremental']['total_tokens']/a['stable']['stock']['total_tokens']
    gate = saving >= .1 and all(r['saving_vs_stock'] > 0 for r in per_repeat.values()) and not losses and stable_ratio <= 1.05
    report = {'status': 'passed_accounting_and_full_replay_equivalence', 'requests_checked': requests_checked,
        'view_outputs_compared': comparisons, 'full_replay_unique_evaluations_offline': evaluations,
        'incremental_live_evaluations': sum(r['refresh_evaluations'] for r in summary['trials']),
        'usage': sums, 'paired_accuracy_losses_vs_stock': losses, 'restore_repeat_tokens': per_repeat,
        'restore_saving_vs_stock': saving, 'stable_token_ratio': stable_ratio, 'pilot_gate_passed': gate,
        'interpretation': 'Pilot gate is not statistical noninferiority; only four independent questions. Full replay comparisons are offline, never additional charged model calls.'}
    save(output/'audit.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('prepare', 'live', 'audit'))
    parser.add_argument('--output', required=True, type=Path); args = parser.parse_args()
    {'prepare': prepare, 'live': live, 'audit': audit}[args.command](args.output.resolve())
