"""Fresh official Concord, original flat/tree, and two tree-retention variants."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time
from experiments.concord_refine import pilot as common
from .projection import MODES, NativeProjection, TreePolicy, MIN_NET_BYTES, BUDGET, FORMAT

base, ROOT, BENCH, DATA = common.base, common.ROOT, common.BENCH, common.DATA
save, append, check = common.save, common.append, common.check
OFFICIAL, loop = common.OFFICIAL, common.loop
N = 8
SALT = 'concord-original-tree-retention-20261025-v1'


def screen(output):
    output.mkdir(parents=True,exist_ok=False)
    roots=('concord-demand-three-arm-20261023','concord-holdout-short-20261023',
           'concord-refine-fresh-20261025')
    totals={m:{'requests':0,'active':0,'stock_bytes':0,'sent_bytes':0,
        'gate_deferred':0,'new_retained':0,'protected_requests':0} for m in MODES}
    difference={'tree_gate':0,'gate_retain':0};trajectories=0
    for root in roots:
        for path in sorted((ROOT/'runs'/root/'trials').glob('*--tree/projection.jsonl')):
            policies={m:TreePolicy(m) for m in MODES};trajectories+=1
            for r in common.lines(path):
                parts={int(k):v for k,v in r['observation_parts'].items()}
                outputs={m:policies[m].step(r['stock_messages'],parts) for m in MODES}
                difference['tree_gate']+=outputs['tree'][0]!=outputs['tree_gate'][0]
                difference['gate_retain']+=outputs['tree_gate'][0]!=outputs['tree_retain'][0]
                for m,(_,s) in outputs.items():
                    t=totals[m];t['requests']+=1;t['active']+=s['active']
                    t['stock_bytes']+=s['stock_bytes'];t['sent_bytes']+=s['projected_bytes']
                    t['gate_deferred']+=s.get('gate_deferred',False)
                    t['new_retained']+=len(s.get('newly_retained_sources',[]))
                    t['protected_requests']+=bool(s.get('protected_positions',[]))
    report={'status':'offline_only','model_calls':0,'trajectories':trajectories,
        'totals':totals,'same_history_differences':difference,
        'scope':'Previously used actual tree trajectories; fixed actions, byte changes are not measured token or accuracy gains.'}
    save(output/'summary.json',report);print(json.dumps(report),flush=True)


def preflight(output):
    output.mkdir(parents=True,exist_ok=False);base.verify_upstream();rows=[]
    parent=ROOT/'runs/concord-holdout-short-20261023'
    for task in ('hotpotqa-19','hotpotqa-21'):
        folder=parent/'trials'/f'{task}--r1--tree'
        requests=common.lines(folder/'requests.jsonl');responses=common.lines(folder/'responses.jsonl')
        historical=common.lines(folder/'projection.jsonl')
        for mode in MODES:
            paired=[]
            for tag in ('A','B'):
                destination=output/f'{task}--{mode}--{tag}';work=destination/'workspace'
                shutil.copytree(parent/'fixtures'/task/'pristine',work)
                metadata=base.read(work/'task.json');canary='PRIVATE_GRADING_'+tag+'_9573184206'
                metadata['answer']=canary;metadata['supporting_facts']=[canary]
                (work/'task.json').write_bytes(common.canonical(metadata))
                bundle=base.load_hotpot_instance(work);bundle.gold_answer=canary
                bundle.metadata={'answer':canary,'supporting_facts':[canary]}
                assert bundle.adapter.glob('task.json')==[]
                assert bundle.adapter.grep('PRIVATE_GRADING_')==[]
                try:bundle.adapter.read_text('task.json')
                except (ValueError,FileNotFoundError):pass
                else:raise AssertionError('Scoring data exposed to tools')
                race=base.RaceController(base.load_race_patches(BENCH/'patch_candidate_augmented.json',task),delay_steps=0)
                race.apply_a_side_mutations(bundle.runtime);records=[]
                class Replay:
                    cursor=0
                    def chat(self,messages,tools):
                        i=self.cursor;self.cursor+=1
                        assert records[-1]['stock_messages']==historical[i]['stock_messages']
                        assert tools==requests[i]['payload']['tools']
                        assert canary.encode() not in common.canonical({'messages':messages,'tools':tools})
                        return common.response(responses[i],tools)
                replay=Replay();assert loop.block_context_messages is OFFICIAL
                loop.block_context_messages=NativeProjection(OFFICIAL,mode,records.append)
                try:result=base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
                finally:loop.block_context_messages=OFFICIAL
                assert result.stop_reason=='answer' and replay.cursor==len(requests)
                paired.append(json.loads(common.canonical(records)));save(destination/'projections.json',records)
            assert paired[0]==paired[1]
            rows.append({'task':task,'mode':mode,'requests_per_tag':len(requests),
                'stock_projection_exact':True,'grading_canary_absent':True,'tag_inputs_equal':True})
    report={'status':'passed','model_calls':0,'rows':rows};save(output/'summary.json',report)
    print(json.dumps(report),flush=True)


def prepare(output):
    config=common.load_config();config.require_model();commit,official=base.verify_upstream()
    output.mkdir(parents=True,exist_ok=False)
    from datasets import load_from_disk
    dataset=load_from_disk(str(DATA));assert len(dataset)==7405
    excluded={r['benchmark_id'] for r in base.read(BENCH/'pioneer_augmented.json')['hotpotqa']}
    for name in ('concord-query-refresh-fresh-v2-20261024','concord-query-refresh-closed-20261024',
                 'concord-refine-fresh-20261025'):
        excluded.update(base.read(ROOT/'runs'/name/'selection.json')['selected_ids'])
    ids=list(dataset['id']);selected=sorted((i for i in ids if i not in excluded),
        key=lambda i:hashlib.sha256((SALT+i).encode()).hexdigest())[:N]
    if len(selected)!=N:raise ValueError('Insufficient unused questions')
    save(output/'selection.json',{'salt':SALT,'count':N,'excluded_ids':sorted(excluded),
        'selected_ids':selected,'selection_uses_only_id':True})
    prepared={};coverage=[]
    for index,identifier in enumerate(selected,1):
        row=dataset[ids.index(identifier)];task=f'retention-{index:02d}'
        record={'id':task,'benchmark_id':identifier,'question':row['question'],
            'answer':row['answer'],'type':row['type'],'level':row['level']}
        adapter=common.HotpotAdapter.from_pioneer_record(record,DATA,output/'preparation',
            opaque_doc_ids=True,max_grep_per_event=None,max_tool_calls_per_event=1)
        fixture=output/'fixtures'/task;shutil.copytree(adapter.instance_root,fixture/'pristine')
        bundle=base.load_hotpot_instance(adapter.instance_root)
        patches=common.patches_for(bundle.instance_root);race=common.BoundaryRestore(patches)
        receipts=[asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
        if any(r['status']!='mutated' for r in receipts):raise ValueError('Mutation failed')
        shutil.copytree(bundle.instance_root,fixture/'mutated')
        prepared[task]={'benchmark_id':identifier,'patches':[asdict(p) for p in patches],
            'pristine_hashes':base.tree_hashes(fixture/'pristine'),'mutated_hashes':base.tree_hashes(fixture/'mutated')}
        missing=set(row['supporting_facts']['title'])-set(row['context']['title'])
        coverage.append({'task':task,'missing_support_documents':len(missing)})
        if missing:raise ValueError('Dataset contract violation; no task substitution')
    save(output/'dataset-contract-audit.json',coverage)
    trials=[]
    for repeat in (1,2):
        for i,task in enumerate(sorted(prepared,reverse=repeat==2)):
            shift=(i+2*(repeat-1))%len(MODES);order=MODES[shift:]+MODES[:shift]
            for mode in order:trials.append({'task':task,'repeat':repeat,'mode':mode,'id':f'{task}--r{repeat}--{mode}'})
    sources=sorted((ROOT/'experiments').rglob('*.py'))+[ROOT/'agentip/config.py',ROOT/'agentip/model.py']
    protocol={'schema':'concord-original-tree-retention-v1','trials':trials,'prepared_tasks':prepared,
        'model':config.model,'base_url':config.base_url,'budget_guard':1400000,'max_requests':900,
        'max_requests_per_trial':40,'max_response_tokens':1200,'max_events':30,
        'upstream_commit':commit,'adapted_upstream_hashes':official,
        'source_hashes':{str(p.relative_to(ROOT)):base.sha(p) for p in sources},
        'config_sha256':base.sha(ROOT/'config.local.toml'),'fixture_hashes':base.tree_hashes(output/'fixtures'),
        'sample':'8 fresh ID-only ranked distractor questions excluding54 prior IDs; two repeats and5 arms=80 trials. No selection by answer, length, exposure or savings.',
        'workload':'Same constructed first-sentence synchronization workload as preceding fresh-data pilot; original Concord loop and source maintenance. Not original ConcordBench.',
        'primary_endpoint':'All8 questions together, total prompt+completion tokens and official exact match; main table determines overall better/worse. Any later mechanism diagnostics are secondary.',
        'arms':{'stock':'Official Concord plus common generic answer format',
            'flat':'Exact unchanged original whole-block flat selector',
            'tree':'Exact unchanged original whole-block branch-first tree selector',
            'tree_gate':'Original tree selection only changes input when complete serialized net reduction is at least512 UTF8 bytes, guide/catalog included',
            'tree_retain':'Same activation threshold, plus retain valid whole blocks of any source explicitly read_file after this policy previously hid that source. Retention lasts for the task, follows current valid source versions, and may exceed old-evidence budget.'},
        'budget_old_evidence_bytes':BUDGET,'minimum_net_bytes':MIN_NET_BYTES,'common_answer_format':FORMAT,
        'unchanged':'Original ranking, complete blocks, source/version checks, newest tool result, tools, retrieval permissions, model and scoring remain unchanged. No new summaries or snippets.',
        'no_leakage':'Only user query, completed tool actions and current observations/provenance. Never gold/support labels, assistant prose, unexecuted calls or question-specific prompts.',
        'cost':'All actual prompt/completion including cached input, guide/catalog, repeated retrieval and intercepted answers. No selection LLM calls; local work recorded separately.',
        'stop':'Provider/tool/accounting/budget errors stop explicitly without retry, model switching or task replacement.',
        'data_provenance':base.read(DATA.parent/'provenance.json')}
    save(output/'protocol.json',protocol)
    for name in protocol['source_hashes']:
        dest=output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:f.write((ROOT/name).read_bytes())
    check(output,protocol)
    print(json.dumps({'status':'prepared','fresh_tasks':N,'trials':len(trials),'excluded_ids':len(excluded),
        'model':config.model,'budget_guard':protocol['budget_guard']}),flush=True)


def live(output):
    protocol=base.read(output/'protocol.json');check(output,protocol)
    config=common.load_config();budget=common.Budget(output,protocol['budget_guard'],protocol['max_requests'])
    completed=[];trial=None
    try:
        for trial in protocol['trials']:
            check(output,protocol);folder=output/'trials'/trial['id'];folder.mkdir(parents=True,exist_ok=False)
            expected=protocol['prepared_tasks'][trial['task']];work=folder/'workspace'
            shutil.copytree(output/'fixtures'/trial['task']/'pristine',work)
            bundle=base.load_hotpot_instance(work)
            race=common.BoundaryRestore([common.RacePatch.from_mapping(x) for x in expected['patches']])
            race.apply_a_side_mutations(bundle.runtime);base.check_hashes(work,expected['mutated_hashes'])
            latch=base.StopOnToolError(bundle.registry);bundle.registry=latch
            def before():latch.check();check(output,protocol)
            provider=common.StrictProvider(config,protocol,folder,budget,before)
            records=[];projection_seconds=0.0
            def record(value):records.append(value);append(folder/'projection.jsonl',value)
            hook=NativeProjection(OFFICIAL,trial['mode'],record)
            def timed_projection(*args,**kwargs):
                nonlocal projection_seconds
                started=time.perf_counter();out=hook(*args,**kwargs)
                projection_seconds+=time.perf_counter()-started;return out
            assert loop.block_context_messages is OFFICIAL;loop.block_context_messages=timed_projection
            start=time.perf_counter()
            try:result=base.run_instance(bundle,provider,policy='block_context',max_events=30,race_controller=race)
            finally:loop.block_context_messages=OFFICIAL
            save(folder/'trace.json',base.result_to_dict(result,bundle));save(folder/'raw-messages.json',result.messages)
            m={**trial,'answer':result.final_answer,'gold':bundle.gold_answer,
                'exact_match':base.exact_match(result.final_answer,bundle.gold_answer),
                'token_f1':base.token_f1(result.final_answer,bundle.gold_answer),'requests':provider.responses,
                'prompt_tokens':provider.prompt_tokens,'completion_tokens':provider.completion_tokens,
                'total_tokens':provider.total_tokens,'cached_tokens':provider.cached_tokens,
                'uncached_prompt_tokens':provider.prompt_tokens-provider.cached_tokens,
                'tool_call_count':result.tool_call_count,'resend_answer_count':result.resend_answer_count,
                'active_requests':sum(r['statistics']['active'] for r in records),
                'gate_deferred_requests':sum(r['statistics'].get('gate_deferred',False) for r in records),
                'new_retained_source_events':sum(len(r['statistics'].get('newly_retained_sources',[])) for r in records),
                'protected_requests':sum(bool(r['statistics'].get('protected_positions',[])) for r in records),
                'max_protected_budget_excess':max((r['statistics'].get('protected_budget_excess',0) for r in records),default=0),
                'tree_gate_different':sum(not r['tree_gate_same'] for r in records),
                'gate_retain_different':sum(not r['gate_retain_same'] for r in records),
                'projection_and_shadow_seconds':projection_seconds,'elapsed_seconds':time.perf_counter()-start,
                'stop_reason':result.stop_reason}
            save(folder/'metrics.json',m);latch.check()
            if asdict(result.token_usage)!=asdict(provider.usage) or provider.responses!=len(records):raise ValueError('Accounting mismatch')
            if result.stop_reason!='answer' or not race.applied:raise ValueError('Incomplete agent run')
            base.check_hashes(work,expected['pristine_hashes']);completed.append(m)
            print(json.dumps({'completed':len(completed),'of':len(protocol['trials']),'trial':trial['id'],
                'em':m['exact_match'],'tokens':m['total_tokens'],'active':m['active_requests'],
                'gate_deferred':m['gate_deferred_requests'],'retained_events':m['new_retained_source_events']}),flush=True)
        keys=('exact_match','requests','prompt_tokens','completion_tokens','total_tokens','cached_tokens',
            'uncached_prompt_tokens','active_requests','gate_deferred_requests','new_retained_source_events',
            'protected_requests','tree_gate_different','gate_retain_different')
        arms={mode:{key:sum(r[key] for r in completed if r['mode']==mode) for key in keys} for mode in MODES}
        save(output/'summary.json',{'status':'completed','arms':arms,'trials':completed,'usage':base.read(output/'usage.json')})
        print(json.dumps({'status':'completed','arms':arms}),flush=True)
    except Exception as exc:
        reason=config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed:budget.stop(reason)
        save(output/'failure.json',{'status':'stopped_no_retry','trial':trial,'failure':reason,'completed':completed})
        raise RuntimeError(reason) from None


def audit(output):
    protocol=base.read(output/'protocol.json');check(output,protocol)
    summary=base.read(output/'summary.json');root=output/'audit-replay';root.mkdir(exist_ok=False)
    sums=dict.fromkeys(('prompt_tokens','completion_tokens','total_tokens','cached_tokens'),0);count=0
    for trial in protocol['trials']:
        folder=output/'trials'/trial['id'];m=base.read(folder/'metrics.json')
        req,res,pro=[common.lines(folder/f) for f in ('requests.jsonl','responses.jsonl','projection.jsonl')]
        assert len(req)==len(res)==len(pro)==m['requests']
        subtotals=dict.fromkeys(sums,0);policy=TreePolicy(trial['mode'])
        for a,b,c in zip(req,res,pro,strict=True):
            assert a['payload']['messages']==c['sent_messages']
            assert hashlib.sha256(common.canonical(a['payload'])).hexdigest()==a['payload_sha256']
            assert json.loads(b['raw_response'])==b['response']
            assert hashlib.sha256(b['raw_response'].encode()).hexdigest()==b['raw_response_sha256']
            parts={int(k):v for k,v in c['observation_parts'].items()}
            sent,stats=policy.step(c['stock_messages'],parts)
            assert sent==c['sent_messages'] and json.loads(common.canonical(stats))==c['statistics']
            for k in subtotals:subtotals[k]+=b['response']['usage']['prompt_tokens_details']['cached_tokens'] if k=='cached_tokens' else b['response']['usage'][k]
            count+=1
        for k in subtotals:assert subtotals[k]==m[k];sums[k]+=subtotals[k]
        work=root/trial['id'];shutil.copytree(output/'fixtures'/trial['task']/'pristine',work)
        bundle=base.load_hotpot_instance(work)
        race=common.BoundaryRestore([common.RacePatch.from_mapping(x) for x in protocol['prepared_tasks'][trial['task']]['patches']])
        race.apply_a_side_mutations(bundle.runtime);records=[]
        class Replay:
            cursor=0
            def chat(self,messages,tools):
                i=self.cursor;self.cursor+=1
                assert messages==req[i]['payload']['messages'] and tools==req[i]['payload']['tools']
                assert json.loads(common.canonical(records[-1]))==pro[i]
                return common.response(res[i],tools)
        replay=Replay();assert loop.block_context_messages is OFFICIAL
        loop.block_context_messages=NativeProjection(OFFICIAL,trial['mode'],records.append)
        try:result=base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
        finally:loop.block_context_messages=OFFICIAL
        assert replay.cursor==len(req)
        assert json.loads(common.canonical(base.result_to_dict(result,bundle)))==base.read(folder/'trace.json')
        base.check_hashes(work,protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
    ledger=summary['usage']
    for k in sums:assert sums[k]==ledger['reported_'+k]
    assert count==ledger['attempted_requests']==ledger['responses']
    pairs={(r['task'],r['repeat'],r['mode']):r for r in summary['trials']}
    losses={mode:[{'task':t,'repeat':r} for (t,r,m),v in pairs.items() if m=='stock' and v['exact_match'] and not pairs[t,r,mode]['exact_match']] for mode in MODES}
    repeats={r:{m:sum(v['total_tokens'] for v in summary['trials'] if v['repeat']==r and v['mode']==m) for m in MODES} for r in (1,2)}
    report={'status':'passed','model_calls_in_audit':0,'native_trials_replayed':len(protocol['trials']),
        'requests_checked':count,'usage':sums,'paired_exact_match_losses_vs_stock':losses,'repeat_tokens':repeats}
    save(output/'audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('screen','preflight','prepare','live','audit'))
    parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    globals()[a.command](a.output.resolve())
