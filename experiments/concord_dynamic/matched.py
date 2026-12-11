"""Prespecified mechanism control: branch all arms from the same recorded native prefix.

Use every task whose first-repeat stock trajectory activates the frozen demand
policy. Reuse only the prefix before activation; all three suffixes are newly
generated. Full-task comparisons charge the same measured prefix to each arm.
Actual new API spending is a separate ledger, never inflated with replay usage.
"""
import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import tempfile

from . import pilot as p
from .projection import NativeProjection, project, CONTROL_MODES
from experiments.concord_migration.transport import Budget, StrictProvider, canonical, strict_usage, _parse_message
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall

PARENT = p.ROOT/'runs/concord-dynamic-new-20261023'
KEYS = ('prompt_tokens','completion_tokens','total_tokens','cached_tokens')


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def usage(rows):
    total=dict.fromkeys(KEYS,0)
    for row in rows:
        u=row['response']['usage']; cached=strict_usage(u)
        for k in KEYS: total[k]+=cached if k=='cached_tokens' else u[k]
    return total


def response(row, tools):
    body=row['response']; calls,content,finish=_parse_message(body,tools)
    u=body['usage']
    return LLMResponse(content=content,tool_calls=[ToolCall(**c) for c in calls],
        finish_reason=finish,usage=TokenUsage(u['prompt_tokens'],u['completion_tokens'],u['total_tokens']))


def check(output,protocol):
    p.check(output,protocol)
    for name,digest in protocol['parent_hashes'].items():
        if p.base.sha(PARENT/name)!=digest: raise ValueError('Recorded parent changed: '+name)


def prepare(output):
    parent=p.base.read(PARENT/'protocol.json'); p.check(PARENT,parent)
    ledger=p.base.read(PARENT/'usage.json')
    assert p.base.read(PARENT/'audit.json')['status']=='passed'
    output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(PARENT/'fixtures',output/'fixtures')
    tasks={}; paths=[PARENT/name for name in ('protocol.json','summary.json','usage.json','audit.json')]
    for task in parent['tasks']:
        folder=PARENT/'trials'/(task+'--r1--stock')
        paths.extend(folder/name for name in ('requests.jsonl','responses.jsonl','projection.jsonl','metrics.json'))
        projections=lines(folder/'projection.jsonl')
        for index,record in enumerate(projections):
            parts={int(k):v for k,v in record['observation_parts'].items()}
            _,stats=project(record['stock_messages'],parts,'flat')
            if stats['active']:
                rows=lines(folder/'responses.jsonl')[:index]
                tasks[task]={'prefix_requests':index,'prefix_usage':usage(rows),
                             'parent_trial':folder.name}
                break
    permutations=[CONTROL_MODES[i:]+CONTROL_MODES[:i] for i in range(len(CONTROL_MODES))]
    trials=[{'task':task,'mode':mode,'id':task+'--'+mode}
            for i,task in enumerate(tasks) for mode in permutations[i%len(CONTROL_MODES)]]
    protocol={**parent,'schema':'concord-dynamic-prespecified-controls-v1',
        'tasks':list(tasks),'trials':trials,'repeats':1,'matched_prefixes':tasks,
        'posthoc':False,'selection_rule':'Every parent repeat-1 stock trajectory with any demand activation; first such request is fork point. No selection by answer or savings.',
        'purpose':'Predeclared matched-prefix mechanism controls: static relevance and dynamic retrieval working set. Same tasks as primary, not independent new examples.',
        'cost_rule':'Per-arm full task cost = recorded actual prefix usage + newly billed suffix usage. Actual additional spending counts suffix calls only.',
        'parent_actual_tokens':ledger['reported_total_tokens'],
        'combined_token_guard':2000000,'budget_guard':min(500000,2000000-ledger['reported_total_tokens']),
        'max_requests':300,
        'parent_hashes':{str(path.relative_to(PARENT)):p.base.sha(path) for path in paths},
        'source_hashes':{**parent['source_hashes'],str(Path(__file__).resolve().relative_to(p.ROOT)):p.base.sha(__file__)}}
    p.save(output/'protocol.json',protocol)
    for name,digest in protocol['source_hashes'].items():
        target=output/'code_snapshot'/name; target.parent.mkdir(parents=True,exist_ok=True)
        data=(p.ROOT/name).read_bytes(); assert hashlib.sha256(data).hexdigest()==digest
        with target.open('xb') as f: f.write(data)
    p.save(output/'selection.json',tasks)
    print(json.dumps({'status':'prepared_no_api','tasks':list(tasks),'trials':len(trials),
        'additional_token_guard':protocol['budget_guard'],'prefixes':tasks}),flush=True)


def execute(output,protocol,trial,folder,suffix_provider,record):
    prefix=protocol['matched_prefixes'][trial['task']]
    parent=PARENT/'trials'/prefix['parent_trial']
    old_requests=lines(parent/'requests.jsonl')[:prefix['prefix_requests']]
    old_responses=lines(parent/'responses.jsonl')[:prefix['prefix_requests']]
    work=folder/'workspace'; shutil.copytree(output/'fixtures'/trial['task']/'pristine',work)
    bundle=p.base.load_hotpot_instance(work)
    race=p.base.RaceController(p.base.load_race_patches(p.BENCH/'patch_candidate_augmented.json',trial['task']),delay_steps=0)
    race.apply_a_side_mutations(bundle.runtime)
    latch=p.base.StopOnToolError(bundle.registry); bundle.registry=latch
    class Hybrid:
        cursor=0
        def chat(self,messages,tools):
            latch.check()
            if self.cursor<len(old_requests):
                expected=old_requests[self.cursor]['payload']
                assert messages==expected['messages'] and tools==expected['tools']
                result=response(old_responses[self.cursor],tools)
            else:
                result=suffix_provider.chat(messages,tools)
            self.cursor+=1
            return result
    hybrid=Hybrid(); hook=NativeProjection(p.OFFICIAL_PROJECT,trial['mode'],record)
    assert p.loop.block_context_messages is p.OFFICIAL_PROJECT
    p.loop.block_context_messages=hook
    try:
        result=p.base.run_instance(bundle,hybrid,policy='block_context',max_events=30,race_controller=race)
    finally:
        p.loop.block_context_messages=p.OFFICIAL_PROJECT
    latch.check()
    assert result.stop_reason=='answer'
    assert race.applied
    assert p.base.tree_hashes(work)==protocol['prepared_tasks'][trial['task']]['pristine_hashes']
    return result,bundle


def live(output):
    protocol=p.base.read(output/'protocol.json'); check(output,protocol)
    config=p.load_config(); budget=Budget(output,protocol['budget_guard'],protocol['max_requests'])
    completed=[]; trial=None
    try:
        for trial in protocol['trials']:
            folder=output/'trials'/trial['id']; folder.mkdir(parents=True,exist_ok=False)
            provider=StrictProvider(config,protocol,folder,budget,lambda:check(output,protocol))
            records=[]
            def record(v): records.append(v);p.append(folder/'projection.jsonl',v)
            result,bundle=execute(output,protocol,trial,folder,provider,record)
            prefix=protocol['matched_prefixes'][trial['task']]
            live_cost={k:getattr(provider,k) for k in KEYS}
            full={k:prefix['prefix_usage'][k]+live_cost[k] for k in KEYS}
            assert asdict(result.token_usage)=={k:full[k] for k in KEYS if k!='cached_tokens'}
            assert len(records)==result.llm_call_count==prefix['prefix_requests']+provider.responses
            metrics={**trial,**full,'prefix_usage':prefix['prefix_usage'],'new_usage':live_cost,
                'prefix_requests':prefix['prefix_requests'],'new_requests':provider.responses,
                'requests':result.llm_call_count,'answer':result.final_answer,'gold':bundle.gold_answer,
                'exact_match':p.base.exact_match(result.final_answer,bundle.gold_answer),
                'token_f1':p.base.token_f1(result.final_answer,bundle.gold_answer),
                'resend_answer_count':result.resend_answer_count}
            p.save(folder/'trace.json',p.base.result_to_dict(result,bundle))
            p.save(folder/'metrics.json',metrics); completed.append(metrics)
            print(json.dumps({'completed':len(completed),'of':len(protocol['trials']),**metrics}),flush=True)
        arms={m:{k:sum(r[k] for r in completed if r['mode']==m) for k in (*KEYS,'exact_match','requests','new_requests')}
              for m in CONTROL_MODES}
        p.save(output/'summary.json',{'status':'completed','trials':completed,'arms':arms,
            'actual_additional_spending':p.base.read(output/'usage.json'),
            'combined_actual_tokens':protocol['parent_actual_tokens']+budget.used})
        print(json.dumps({'status':'completed','arms':arms,'combined_actual_tokens':protocol['parent_actual_tokens']+budget.used}),flush=True)
    except Exception as exc:
        reason=config.redact(type(exc).__name__+': '+str(exc))
        if not budget.failed: budget.stop(reason)
        p.save(output/'failure.json',{'status':'stopped_no_retry','failure':reason,'trial':trial,'completed':completed})
        raise RuntimeError(reason) from None


def audit(output,destination):
    protocol=p.base.read(output/'protocol.json');check(output,protocol)
    summary=p.base.read(output/'summary.json');ledger=p.base.read(output/'usage.json')
    replay_root=Path(tempfile.mkdtemp(prefix='audit-replay-',dir=output))
    total=dict.fromkeys(KEYS,0);ids=[];fork_stocks={}
    for name,digest in protocol['source_hashes'].items():
        assert p.base.sha(output/'code_snapshot'/name)==digest
    for trial in protocol['trials']:
        folder=output/'trials'/trial['id']
        requests,responses,projections=[lines(folder/name) for name in ('requests.jsonl','responses.jsonl','projection.jsonl')]
        metrics=p.base.read(folder/'metrics.json')
        assert metrics==next(r for r in summary['trials'] if r['id']==trial['id'])
        prefix=protocol['matched_prefixes'][trial['task']]
        count=prefix['prefix_requests']
        fork_stocks[(trial['task'],trial['mode'])]=projections[count]['stock_messages']
        assert len(requests)==len(responses)==metrics['new_requests']
        assert len(projections)==count+len(requests)
        for req,res,proj in zip(requests,responses,projections[count:]):
            assert hashlib.sha256(canonical(req['payload'])).hexdigest()==req['payload_sha256']
            assert req['payload']['messages']==proj['sent_messages']
            assert req['request_number']==res['request_number'];ids.append(req['request_number'])
            assert json.loads(res['raw_response'])==res['response']
            assert hashlib.sha256(res['raw_response'].encode()).hexdigest()==res['raw_response_sha256']
        actual=usage(responses)
        assert actual==metrics['new_usage']
        for k in KEYS:
            total[k]+=actual[k]
            assert metrics[k]==prefix['prefix_usage'][k]+actual[k]
        replayed=[]
        class Replay:
            cursor=0
            def chat(self,messages,tools):
                expected=requests[self.cursor]['payload']
                assert messages==expected['messages'] and tools==expected['tools']
                answer=response(responses[self.cursor],tools);self.cursor+=1
                return answer
        replay=Replay()
        result,bundle=execute(output,protocol,trial,replay_root/trial['id'],replay,replayed.append)
        assert json.loads(canonical(replayed))==projections
        assert replay.cursor==len(responses)
        assert canonical(p.base.result_to_dict(result,bundle))==canonical(p.base.read(folder/'trace.json'))
        assert p.base.exact_match(result.final_answer,bundle.gold_answer)==metrics['exact_match']
    assert sorted(ids)==list(range(1,len(ids)+1))
    assert ledger['accounting_complete'] and not ledger['failed']
    assert ledger['attempted_requests']==ledger['responses']==len(ids)
    for k in KEYS: assert total[k]==ledger['reported_'+k]
    for task in protocol['tasks']:
        assert all(fork_stocks[(task,mode)]==fork_stocks[(task,'stock')] for mode in CONTROL_MODES)
    for mode,arm in summary['arms'].items():
        for k,v in arm.items(): assert v==sum(r[k] for r in summary['trials'] if r['mode']==mode)
    result={'status':'passed','trials':len(protocol['trials']),'new_requests':len(ids),
        'new_usage':total,'fork_stock_histories_identical':True,'arms':summary['arms'],
        'combined_actual_tokens':protocol['parent_actual_tokens']+total['total_tokens'],
        'model_calls_in_audit':0}
    p.save(destination,result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','live','audit'])
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--audit-output',type=Path)
    args=parser.parse_args()
    if args.command=='audit':
        if args.audit_output is None: parser.error('--audit-output required')
        audit(args.output.resolve(),args.audit_output.resolve())
    else: {'prepare':prepare,'live':live}[args.command](args.output.resolve())
