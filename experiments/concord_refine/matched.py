"""Post-hoc mechanism diagnosis from identical official histories.

Select every first-repeat official task where any fixed candidate changes the
input. Selection never uses answers or costs; these are not additional new tasks.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import shutil

from . import pilot as p
from .projection import project


def prepare(parent, output):
    original = p.base.read(parent/'protocol.json'); p.check(parent, original)
    assert p.base.read(parent/'summary.json')['status'] == 'completed'
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(parent/'fixtures', output/'fixtures')
    forks = {}; excluded = []
    for task in sorted(original['prepared_tasks']):
        folder = parent/'trials'/f'{task}--r1--stock'
        records = p.lines(folder/'projection.jsonl')
        fork = None
        for i, r in enumerate(records):
            parts = {int(k):v for k,v in r['observation_parts'].items()}
            if any(project(r['stock_messages'], parts, mode)[0] != r['stock_messages'] for mode in p.MODES if mode != 'stock'):
                fork = i; break
        if fork is None:
            excluded.append(task); continue
        if fork == 0: raise ValueError('Expected nonempty official prefix')
        forks[task] = {'fork': fork, 'folder': str(folder),
            'requests_sha256': p.base.sha(folder/'requests.jsonl'),
            'responses_sha256': p.base.sha(folder/'responses.jsonl')}
    if not forks: raise ValueError('No mechanism exposure in official histories')
    trials = []
    for i, task in enumerate(forks):
        order = p.MODES[i:]+p.MODES[:i]
        for mode in order:
            trials.append({'task':task,'mode':mode,'id':f'{task}--matched--{mode}'})
    protocol = {**original, 'schema':'concord-refine-matched-v1', 'trials':trials,
        'budget_guard':300000, 'max_requests':200, 'forks':forks, 'excluded_no_exposure':excluded,
        'parent':str(parent), 'parent_protocol_sha256':p.base.sha(parent/'protocol.json'),
        'fixture_hashes':p.base.tree_hashes(output/'fixtures'),
        'source_hashes':{**original['source_hashes'],str(Path(__file__).relative_to(p.ROOT)):p.base.sha(Path(__file__))},
        'selection':'Post-hoc all first-repeat stock histories with any candidate projection difference; earliest such boundary, no correctness/cost selection.',
        'cost':'Full task comparison includes actual recorded prefix plus new suffix. Actual new billing counts suffix only. No extra independent tasks.',
        'interpretation':'Within-history mechanism diagnosis; cannot replace the primary experiment or prove generalization.'}
    p.save(output/'protocol.json',protocol)
    print(json.dumps({'prepared':len(trials),'forks':{t:f['fork'] for t,f in forks.items()},'excluded_no_exposure':excluded}),flush=True)


def context(output, protocol, trial, root):
    f = protocol['forks'][trial['task']]; old = Path(f['folder'])
    assert p.base.sha(old/'requests.jsonl') == f['requests_sha256']
    assert p.base.sha(old/'responses.jsonl') == f['responses_sha256']
    requests, responses = p.lines(old/'requests.jsonl'), p.lines(old/'responses.jsonl')
    folder = root/trial['id']; work = folder/'workspace'
    shutil.copytree(output/'fixtures'/trial['task']/'pristine',work)
    bundle = p.base.load_hotpot_instance(work)
    race = p.BoundaryRestore([p.RacePatch.from_mapping(x) for x in protocol['prepared_tasks'][trial['task']]['patches']])
    race.apply_a_side_mutations(bundle.runtime)
    return f, requests, responses, folder, work, bundle, race


def preflight(output):
    protocol = p.base.read(output/'protocol.json'); p.check(output, protocol)
    rows=[]; root=output/'preflight'; root.mkdir(exist_ok=False)
    for trial in protocol['trials']:
        f, requests, responses, folder, work, bundle, race = context(output,protocol,trial,root)
        records=[]
        class Replay:
            cursor=0
            def chat(self,messages,tools):
                i=self.cursor;self.cursor+=1
                if i<f['fork'] or trial['mode']=='stock':
                    assert messages==requests[i]['payload']['messages']
                    assert tools==requests[i]['payload']['tools']
                return p.response(responses[i],tools)
        replay=Replay();assert p.loop.block_context_messages is p.OFFICIAL
        p.loop.block_context_messages=p.NativeProjection(p.OFFICIAL,trial['mode'],records.append)
        try:
            result=p.base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
        finally:p.loop.block_context_messages=p.OFFICIAL
        assert result.stop_reason=='answer' and replay.cursor==len(requests)
        p.save(folder/'projection.json',records)
        rows.append({**trial,'prefix_exact':True,'fork':f['fork'],'requests':replay.cursor})
    p.save(output/'preflight.json',{'status':'passed','model_calls':0,'rows':rows})
    print(json.dumps({'status':'passed','trajectories':len(rows),'model_calls':0}),flush=True)


def live(output):
    protocol=p.base.read(output/'protocol.json');p.check(output,protocol)
    assert p.base.read(output/'preflight.json')['status']=='passed'
    config=p.load_config();budget=p.Budget(output,protocol['budget_guard'],protocol['max_requests'])
    completed=[];trial=None
    try:
        for trial in protocol['trials']:
            p.check(output,protocol)
            f,requests,responses,folder,work,bundle,race=context(output,protocol,trial,output/'trials')
            latch=p.base.StopOnToolError(bundle.registry);bundle.registry=latch
            def before():latch.check();p.check(output,protocol)
            provider=p.StrictProvider(config,protocol,folder,budget,before)
            records=[]
            def record(v):records.append(v);p.append(folder/'projection.jsonl',v)
            class Prefix:
                cursor=0
                def chat(self,messages,tools):
                    i=self.cursor;self.cursor+=1
                    if i>=f['fork']:return provider.chat(messages,tools)
                    assert messages==requests[i]['payload']['messages']
                    assert tools==requests[i]['payload']['tools']
                    return p.response(responses[i],tools)
            replay=Prefix();assert p.loop.block_context_messages is p.OFFICIAL
            p.loop.block_context_messages=p.NativeProjection(p.OFFICIAL,trial['mode'],record)
            try:result=p.base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
            finally:p.loop.block_context_messages=p.OFFICIAL
            p.save(folder/'trace.json',p.base.result_to_dict(result,bundle))
            prefix={k:sum(r['response']['usage'][k] for r in responses[:f['fork']]) for k in ('prompt_tokens','completion_tokens','total_tokens')}
            full={k:prefix[k]+getattr(provider,k) for k in prefix}
            assert asdict(result.token_usage)==full and replay.cursor==len(records)
            m={**trial,**full,'requests':replay.cursor,'prefix_tokens':prefix['total_tokens'],
                'prefix_requests':f['fork'],'new_tokens':provider.total_tokens,'new_requests':provider.responses,
                'new_cached_tokens':provider.cached_tokens,'exact_match':p.base.exact_match(result.final_answer,bundle.gold_answer),
                'answer':result.final_answer,'gold':bundle.gold_answer,'stop_reason':result.stop_reason,
                'active_new_requests':sum(r['statistics']['active'] for r in records[f['fork']:])}
            p.save(folder/'metrics.json',m);latch.check()
            if result.stop_reason!='answer' or not race.applied:raise ValueError('Continuation incomplete')
            p.base.check_hashes(work,protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
            completed.append(m)
            print(json.dumps({'completed':len(completed),'of':len(protocol['trials']),'trial':trial['id'],
                'em':m['exact_match'],'full_tokens':m['total_tokens'],'new_tokens':m['new_tokens']}),flush=True)
        keys=('exact_match','total_tokens','prompt_tokens','completion_tokens','new_tokens','requests','new_requests','active_new_requests')
        arms={mode:{k:sum(r[k] for r in completed if r['mode']==mode) for k in keys} for mode in p.MODES}
        p.save(output/'summary.json',{'status':'completed','arms':arms,'trials':completed,'usage':p.base.read(output/'usage.json')})
        print(json.dumps({'status':'completed','arms':arms}),flush=True)
    except Exception as exc:
        reason=config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed:budget.stop(reason)
        p.save(output/'failure.json',{'status':'stopped_no_retry','trial':trial,'reason':reason,'completed':completed})
        raise RuntimeError(reason) from None


def audit(output):
    protocol=p.base.read(output/'protocol.json');p.check(output,protocol)
    summary=p.base.read(output/'summary.json');root=output/'audit-replay';root.mkdir(exist_ok=False)
    total=count=0
    for trial in protocol['trials']:
        folder=output/'trials'/trial['id'];f=protocol['forks'][trial['task']]
        old=Path(f['folder']);req=p.lines(folder/'requests.jsonl');res=p.lines(folder/'responses.jsonl')
        pro=p.lines(folder/'projection.jsonl');m=p.base.read(folder/'metrics.json')
        assert len(req)==len(res)==len(pro)-f['fork']==m['new_requests']
        assert sum(r['response']['usage']['total_tokens'] for r in res)==m['new_tokens']
        for a,b in zip(req,pro[f['fork']:],strict=True):
            assert a['payload']['messages']==b['sent_messages']
            assert hashlib.sha256(p.canonical(a['payload'])).hexdigest()==a['payload_sha256']
        requests=p.lines(old/'requests.jsonl')[:f['fork']]+req
        responses=p.lines(old/'responses.jsonl')[:f['fork']]+res
        _,_,_,_,work,bundle,race=context(output,protocol,trial,root);records=[]
        class Replay:
            cursor=0
            def chat(self,messages,tools):
                i=self.cursor;self.cursor+=1
                assert messages==requests[i]['payload']['messages'] and tools==requests[i]['payload']['tools']
                assert p.canonical(records[-1])==p.canonical(pro[i])
                return p.response(responses[i],tools)
        replay=Replay();assert p.loop.block_context_messages is p.OFFICIAL
        p.loop.block_context_messages=p.NativeProjection(p.OFFICIAL,trial['mode'],records.append)
        try:result=p.base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
        finally:p.loop.block_context_messages=p.OFFICIAL
        assert p.canonical(p.base.result_to_dict(result,bundle))==p.canonical(p.base.read(folder/'trace.json'))
        assert replay.cursor==m['requests']
        p.base.check_hashes(work,protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
        total+=m['new_tokens'];count+=len(req)
    assert total==summary['usage']['reported_total_tokens']
    assert count==summary['usage']['responses']==summary['usage']['attempted_requests']
    report={'status':'passed','native_trials_replayed':len(protocol['trials']),
        'new_requests_checked':count,'actual_new_tokens':total,'model_calls_in_audit':0}
    p.save(output/'audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','preflight','live','audit'))
    parser.add_argument('--parent',type=Path);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='prepare':prepare(a.parent.resolve(),a.output.resolve())
    else:globals()[a.command](a.output.resolve())
