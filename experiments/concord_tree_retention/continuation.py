"""Finish untouched trials after a documented max-events outcome stopped the batch.

Never retry an executed trial. Preserve the original failed ledger and count
max_events as a failed answer with its full measured cost, at the same cap.
Provider, tool, provenance and accounting errors still stop explicitly.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time
from . import pilot as p


def prepare(parent,output):
    original=p.base.read(parent/'protocol.json');p.check(parent,original)
    failure=p.base.read(parent/'failure.json');ledger=p.base.read(parent/'usage.json')
    failed=parent/'trials'/failure['trial']['id']
    assert p.base.read(failed/'metrics.json')['stop_reason']=='max_events'
    assert ledger['attempted_requests']==ledger['responses']
    old=[];remaining=[];missing_started=False;hashes={}
    for trial in original['trials']:
        folder=parent/'trials'/trial['id']
        if not folder.exists():missing_started=True;remaining.append(trial);continue
        assert not missing_started
        metrics=p.base.read(folder/'metrics.json')
        assert metrics['stop_reason'] in ('answer','max_events')
        requests=p.common.lines(folder/'requests.jsonl');responses=p.common.lines(folder/'responses.jsonl')
        assert len(requests)==len(responses)==metrics['requests']
        assert sum(r['response']['usage']['total_tokens'] for r in responses)==metrics['total_tokens']
        p.base.check_hashes(folder/'workspace',original['prepared_tasks'][trial['task']]['pristine_hashes'])
        old.append(metrics)
        for name in ('requests.jsonl','responses.jsonl','projection.jsonl','metrics.json','trace.json'):
            hashes[str((folder/name).relative_to(parent))]=p.base.sha(folder/name)
    assert sum(r['total_tokens'] for r in old)==ledger['reported_total_tokens']
    assert sum(r['requests'] for r in old)==ledger['responses']
    assert len(old)==len(failure['completed'])+1
    output.mkdir(parents=True,exist_ok=False);shutil.copytree(parent/'fixtures',output/'fixtures')
    source=Path(__file__).resolve()
    protocol={**original,'schema':'concord-tree-retention-unstarted-continuation-v1','trials':remaining,
        'parent':str(parent),'parent_protocol_sha256':p.base.sha(parent/'protocol.json'),
        'parent_artifact_hashes':hashes,'recorded_trials':old,
        'budget_guard':original['budget_guard']-ledger['reported_total_tokens'],
        'max_requests':original['max_requests']-ledger['attempted_requests'],
        'combined_token_guard':original['budget_guard'],'combined_request_guard':original['max_requests'],
        'fixture_hashes':p.base.tree_hashes(output/'fixtures'),
        'source_hashes':{**original['source_hashes'],str(source.relative_to(p.ROOT)):p.base.sha(source)},
        'reason':'Original tree reached the existing30-event cap. That is a model failure outcome, not a transport failure. The initial runner aborted. Retain all24 executed trials including this failure and finish only56 untouched planned trials. No reruns, replacements, new policy or score tuning.',
        'stop':'At same30-event cap, max_events means failed answer with full cost and continue independent untouched trial. Provider/tool/accounting/source/budget errors still abort; no retry or model switch.'}
    p.save(output/'protocol.json',protocol);p.check(output,protocol)
    print(json.dumps({'status':'prepared_unstarted_only','retained_executed':len(old),'remaining':len(remaining),
        'retained_max_events_failures':sum(r['stop_reason']=='max_events' for r in old),
        'remaining_budget':protocol['budget_guard'],'original_combined_guard':original['budget_guard']}),flush=True)


def live(output):
    protocol=p.base.read(output/'protocol.json');p.check(output,protocol)
    parent=Path(protocol['parent']);assert p.base.sha(parent/'protocol.json')==protocol['parent_protocol_sha256']
    for name,digest in protocol['parent_artifact_hashes'].items():assert p.base.sha(parent/name)==digest
    config=p.common.load_config();budget=p.common.Budget(output,protocol['budget_guard'],protocol['max_requests'])
    completed=[];trial=None
    try:
        for trial in protocol['trials']:
            p.check(output,protocol)
            assert not (parent/'trials'/trial['id']).exists()
            folder=output/'trials'/trial['id'];folder.mkdir(parents=True,exist_ok=False)
            expected=protocol['prepared_tasks'][trial['task']];work=folder/'workspace'
            shutil.copytree(output/'fixtures'/trial['task']/'pristine',work)
            bundle=p.base.load_hotpot_instance(work)
            race=p.common.BoundaryRestore([p.common.RacePatch.from_mapping(x) for x in expected['patches']])
            race.apply_a_side_mutations(bundle.runtime);p.base.check_hashes(work,expected['mutated_hashes'])
            latch=p.base.StopOnToolError(bundle.registry);bundle.registry=latch
            def before():latch.check();p.check(output,protocol)
            provider=p.common.StrictProvider(config,protocol,folder,budget,before);records=[]
            def record(v):records.append(v);p.append(folder/'projection.jsonl',v)
            hook=p.NativeProjection(p.OFFICIAL,trial['mode'],record)
            assert p.loop.block_context_messages is p.OFFICIAL;p.loop.block_context_messages=hook
            started=time.perf_counter()
            try:result=p.base.run_instance(bundle,provider,policy='block_context',max_events=protocol['max_events'],race_controller=race)
            finally:p.loop.block_context_messages=p.OFFICIAL
            p.save(folder/'trace.json',p.base.result_to_dict(result,bundle));p.save(folder/'raw-messages.json',result.messages)
            m={**trial,'answer':result.final_answer,'gold':bundle.gold_answer,
                'exact_match':p.base.exact_match(result.final_answer,bundle.gold_answer),
                'token_f1':p.base.token_f1(result.final_answer,bundle.gold_answer),'requests':provider.responses,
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
                'elapsed_seconds':time.perf_counter()-started,'stop_reason':result.stop_reason}
            p.save(folder/'metrics.json',m);latch.check()
            if asdict(result.token_usage)!=asdict(provider.usage) or provider.responses!=len(records):raise ValueError('Accounting mismatch')
            if result.stop_reason not in ('answer','max_events') or not race.applied:raise ValueError('Unexpected termination')
            if result.stop_reason=='max_events':
                assert not result.final_answer and not m['exact_match'] and result.event_count==30
            p.base.check_hashes(work,expected['pristine_hashes']);completed.append(m)
            print(json.dumps({'completed_remaining':len(completed),'of':len(protocol['trials']),
                'overall_done':len(protocol['recorded_trials'])+len(completed),'trial':trial['id'],
                'em':m['exact_match'],'tokens':m['total_tokens'],'stop':m['stop_reason'],
                'retained_events':m['new_retained_source_events']}),flush=True)
        all_trials=protocol['recorded_trials']+completed
        original=p.base.read(parent/'protocol.json')
        assert [r['id'] for r in all_trials]==[r['id'] for r in original['trials']]
        keys=('exact_match','requests','prompt_tokens','completion_tokens','total_tokens','cached_tokens',
            'uncached_prompt_tokens','active_requests','gate_deferred_requests','new_retained_source_events',
            'protected_requests','tree_gate_different','gate_retain_different')
        arms={mode:{**{k:sum(r[k] for r in all_trials if r['mode']==mode) for k in keys},
            'max_events_failures':sum(r['stop_reason']=='max_events' for r in all_trials if r['mode']==mode)} for mode in p.MODES}
        total=sum(r['total_tokens'] for r in all_trials);requests=sum(r['requests'] for r in all_trials)
        assert total<=protocol['combined_token_guard'] and requests<=protocol['combined_request_guard']
        p.save(output/'summary.json',{'status':'completed_original80_with_failures_counted','arms':arms,
            'trials':all_trials,'new_trials':completed,'continuation_usage':p.base.read(output/'usage.json'),
            'combined_actual_tokens':total,'combined_actual_requests':requests,
            'failed_trials_retained':[r['id'] for r in all_trials if r['stop_reason']=='max_events']})
        print(json.dumps({'status':'completed_original80','arms':arms,'actual_tokens':total,'actual_requests':requests}),flush=True)
    except Exception as exc:
        reason=config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed:budget.stop(reason)
        p.save(output/'failure.json',{'status':'stopped_no_retry','trial':trial,'reason':reason,'completed':completed})
        raise RuntimeError(reason) from None


def audit(output):
    protocol=p.base.read(output/'protocol.json');p.check(output,protocol)
    parent=Path(protocol['parent']);p.check(parent,p.base.read(parent/'protocol.json'))
    for name,digest in protocol['parent_artifact_hashes'].items():assert p.base.sha(parent/name)==digest
    summary=p.base.read(output/'summary.json');root=output/'audit-replay';root.mkdir(exist_ok=False)
    sums=dict.fromkeys(('prompt_tokens','completion_tokens','total_tokens','cached_tokens'),0);count=0
    failed=[];new_sum=0;new_count=0
    for m in summary['trials']:
        origin=parent if (parent/'trials'/m['id']).exists() else output
        folder=origin/'trials'/m['id'];assert p.base.read(folder/'metrics.json')==m
        req,res,pro=[p.common.lines(folder/f) for f in ('requests.jsonl','responses.jsonl','projection.jsonl')]
        assert len(req)==len(res)==len(pro)==m['requests'];sub=dict.fromkeys(sums,0)
        policy=p.TreePolicy(m['mode'])
        for a,b,c in zip(req,res,pro,strict=True):
            assert a['payload']['messages']==c['sent_messages']
            assert hashlib.sha256(p.common.canonical(a['payload'])).hexdigest()==a['payload_sha256']
            assert json.loads(b['raw_response'])==b['response']
            assert hashlib.sha256(b['raw_response'].encode()).hexdigest()==b['raw_response_sha256']
            parts={int(k):v for k,v in c['observation_parts'].items()}
            sent,stats=policy.step(c['stock_messages'],parts)
            assert sent==c['sent_messages'] and json.loads(p.common.canonical(stats))==c['statistics']
            for k in sub:sub[k]+=b['response']['usage']['prompt_tokens_details']['cached_tokens'] if k=='cached_tokens' else b['response']['usage'][k]
        for k in sub:assert sub[k]==m[k];sums[k]+=sub[k]
        count+=len(req)
        if origin==output:new_sum+=m['total_tokens'];new_count+=len(req)
        work=root/m['id'];shutil.copytree(output/'fixtures'/m['task']/'pristine',work)
        bundle=p.base.load_hotpot_instance(work)
        race=p.common.BoundaryRestore([p.common.RacePatch.from_mapping(x) for x in protocol['prepared_tasks'][m['task']]['patches']])
        race.apply_a_side_mutations(bundle.runtime);records=[]
        class Replay:
            cursor=0
            def chat(self,messages,tools):
                i=self.cursor;self.cursor+=1
                assert messages==req[i]['payload']['messages'] and tools==req[i]['payload']['tools']
                assert json.loads(p.common.canonical(records[-1]))==pro[i]
                return p.common.response(res[i],tools)
        replay=Replay();assert p.loop.block_context_messages is p.OFFICIAL
        p.loop.block_context_messages=p.NativeProjection(p.OFFICIAL,m['mode'],records.append)
        try:result=p.base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
        finally:p.loop.block_context_messages=p.OFFICIAL
        assert replay.cursor==len(req)
        assert json.loads(p.common.canonical(p.base.result_to_dict(result,bundle)))==p.base.read(folder/'trace.json')
        p.base.check_hashes(work,protocol['prepared_tasks'][m['task']]['pristine_hashes'])
        if m['stop_reason']=='max_events':failed.append(m['id'])
    assert sums['total_tokens']==summary['combined_actual_tokens'] and count==summary['combined_actual_requests']
    for key in sums:assert sums[key]==p.base.read(parent/'usage.json')['reported_'+key]+p.base.read(output/'usage.json')['reported_'+key]
    assert new_sum==summary['continuation_usage']['reported_total_tokens'] and new_count==summary['continuation_usage']['responses']
    pairs={(m['task'],m['repeat'],m['mode']):m for m in summary['trials']}
    losses={mode:[{'task':t,'repeat':r} for (t,r,m),v in pairs.items() if m=='stock' and v['exact_match'] and not pairs[t,r,mode]['exact_match']] for mode in p.MODES}
    repeats={r:{m:sum(v['total_tokens'] for v in summary['trials'] if v['repeat']==r and v['mode']==m) for m in p.MODES} for r in (1,2)}
    report={'status':'passed_all80_including_failures','model_calls_in_audit':0,'native_trials_replayed':len(summary['trials']),
        'requests_checked':count,'usage':sums,'failed_trials_retained':failed,
        'paired_exact_match_losses_vs_stock':losses,'repeat_tokens':repeats,'no_executed_trial_retried':True}
    p.save(output/'audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','live','audit'))
    parser.add_argument('--parent',type=Path);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    if a.command=='prepare':prepare(a.parent.resolve(),a.output.resolve())
    else:globals()[a.command](a.output.resolve())
