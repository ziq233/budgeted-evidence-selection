"""Reconcile every provider token and replay the full native agent offline."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile

from . import pilot
from .projection import project, NativeProjection, FORMAT, formatted
from experiments.concord_migration.transport import canonical, strict_usage, _parse_message
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def analysis(summary):
    trials = summary['trials']
    cells = {(r['task'],r['repeat'],r['mode']): r for r in trials}
    tasks = sorted({r['task'] for r in trials})
    results = {}
    for mode in ('flat','dynamic'):
        pairs = [(cells[(task,repeat,'stock')],cells[(task,repeat,mode)])
                 for task in tasks for repeat in (1,2)]
        per_repeat = {str(repeat): {
            'stock_tokens':sum(a['total_tokens'] for a,b in pairs if a['repeat']==repeat),
            'candidate_tokens':sum(b['total_tokens'] for a,b in pairs if a['repeat']==repeat),
            'stock_correct':sum(a['exact_match'] for a,b in pairs if a['repeat']==repeat),
            'candidate_correct':sum(b['exact_match'] for a,b in pairs if a['repeat']==repeat)}
            for repeat in (1,2)}
        for row in per_repeat.values():
            row['saving_pct']=100*(1-row['candidate_tokens']/row['stock_tokens'])
        losses = [{'task':a['task'],'repeat':a['repeat'],'stock_answer':a['answer'],
                   'candidate_answer':b['answer'],'gold':a['gold']} for a,b in pairs
                  if a['exact_match'] and not b['exact_match']]
        gains = [{'task':a['task'],'repeat':a['repeat']} for a,b in pairs
                 if not a['exact_match'] and b['exact_match']]
        saving = 100*(1-summary['arms'][mode]['total_tokens']/summary['arms']['stock']['total_tokens'])
        # Task-cluster bootstrap retains the two repetitions together. Sixteen
        # tasks remain sixteen independent units, never thirty-two independent tasks.
        task_costs = {task: (sum(cells[(task,r,'stock')]['total_tokens'] for r in (1,2)),
                            sum(cells[(task,r,mode)]['total_tokens'] for r in (1,2))) for task in tasks}
        rng = random.Random(20261023)
        boots = []
        for _ in range(10000):
            sampled = [task_costs[rng.choice(tasks)] for _ in tasks]
            boots.append(100*(1-sum(b for a,b in sampled)/sum(a for a,b in sampled)))
        boots.sort()
        results[mode] = {'saving_pct':saving,'repeat_results':per_repeat,
            'paired_accuracy_losses':losses,'paired_accuracy_gains':gains,
            'task_cluster_bootstrap_95pct':[boots[249],boots[9749]],
            'stock_screen_passed':saving>=10 and not losses and boots[249]>0 and all(v['saving_pct']>0 for v in per_repeat.values()),
            'interpretation':'Exploratory paired pilot; no statistical noninferiority claim'}
    return results


def run(folder):
    protocol = pilot.base.read(folder/'protocol.json')
    summary = pilot.base.read(folder/'summary.json')
    ledger = pilot.base.read(folder/'usage.json')
    pilot.check(folder,protocol)
    config = pilot.load_config()
    replay_root = Path(tempfile.mkdtemp(prefix='audit-replay-',dir=folder))
    for name,digest in protocol['source_hashes'].items():
        assert pilot.base.sha(folder/'code_snapshot'/name)==digest
    totals = dict.fromkeys(['prompt_tokens','completion_tokens','total_tokens','cached_tokens'],0)
    ids, rows, first, models = [], [], {}, set()
    for trial in protocol['trials']:
        path = folder/'trials'/trial['id']
        requests,responses,projections = [lines(path/name) for name in
            ('requests.jsonl','responses.jsonl','projection.jsonl')]
        metrics = pilot.base.read(path/'metrics.json')
        assert metrics == next(r for r in summary['trials'] if r['id']==trial['id'])
        assert len(requests)==len(responses)==len(projections)==metrics['requests']
        first[(trial['task'],trial['repeat'],trial['mode'])]=requests[0]['payload']
        subtotal=dict.fromkeys(totals,0)
        for request,response,projection in zip(requests,responses,projections):
            wire=canonical(request['payload'])
            assert hashlib.sha256(wire).hexdigest()==request['payload_sha256']
            assert config.api_key.encode() not in wire
            assert request['payload']['model']==protocol['model']
            assert request['request_number']==response['request_number']
            assert json.loads(response['raw_response'])==response['response']
            assert hashlib.sha256(response['raw_response'].encode()).hexdigest()==response['raw_response_sha256']
            assert request['payload']['messages']==projection['sent_messages']
            assert projection['stock_messages']==formatted(projection['official_messages'])
            assert projection['format_contract']==FORMAT
            assert projection['stock_messages'][0]['content'].count(FORMAT)==1
            for kind in ('stock','sent'):
                assert hashlib.sha256(canonical(projection[kind+'_messages'])).hexdigest()==projection[kind+'_sha256']
            parts={int(k):v for k,v in projection['observation_parts'].items()}
            sent,stats=project(projection['stock_messages'],parts,trial['mode'])
            assert sent==projection['sent_messages']
            assert json.loads(canonical(stats))==projection['statistics']
            if trial['mode']=='stock': assert sent==projection['stock_messages']
            flat,_=project(projection['stock_messages'],parts,'flat')
            dynamic,_=project(projection['stock_messages'],parts,'dynamic')
            assert (flat==dynamic)==projection['flat_dynamic_same']
            body=response['response']; models.add(body['model'])
            cached=strict_usage(body['usage']); ids.append(request['request_number'])
            for key in totals:
                value=cached if key=='cached_tokens' else body['usage'][key]
                totals[key]+=value; subtotal[key]+=value
        for key,value in subtotal.items(): assert metrics[key]==value
        work=replay_root/trial['id']
        shutil.copytree(folder/'fixtures'/trial['task']/'pristine',work)
        bundle=pilot.base.load_hotpot_instance(work)
        race=pilot.base.RaceController(pilot.base.load_race_patches(pilot.BENCH/'patch_candidate_augmented.json',trial['task']),delay_steps=0)
        race.apply_a_side_mutations(bundle.runtime)
        replayed=[]
        hook=NativeProjection(pilot.OFFICIAL_PROJECT,trial['mode'],replayed.append)
        class RecordedProvider:
            cursor=0
            def chat(self,messages,tools):
                expected=requests[self.cursor]['payload']
                assert messages==expected['messages'] and tools==expected['tools']
                assert json.loads(canonical(replayed[-1]))==projections[self.cursor]
                body=responses[self.cursor]['response']
                calls,content,finish=_parse_message(body,tools)
                self.cursor+=1
                return LLMResponse(content=content,tool_calls=[ToolCall(**c) for c in calls],
                    finish_reason=finish,usage=TokenUsage(body['usage']['prompt_tokens'],
                    body['usage']['completion_tokens'],body['usage']['total_tokens']))
        provider=RecordedProvider()
        assert pilot.loop.block_context_messages is pilot.OFFICIAL_PROJECT
        pilot.loop.block_context_messages=hook
        try:
            result=pilot.base.run_instance(bundle,provider,policy='block_context',max_events=protocol['max_events'],race_controller=race)
        finally:
            pilot.loop.block_context_messages=pilot.OFFICIAL_PROJECT
        assert result.final_answer==metrics['answer']
        assert result.llm_call_count==provider.cursor==len(requests)
        assert result.stop_reason==metrics['stop_reason']=='answer'
        assert result.resend_answer_count==metrics['resend_answer_count']
        assert asdict(result.token_usage)['total_tokens']==metrics['total_tokens']
        assert pilot.base.exact_match(result.final_answer,bundle.gold_answer)==metrics['exact_match']
        assert pilot.base.token_f1(result.final_answer,bundle.gold_answer)==metrics['token_f1']
        assert pilot.base.tree_hashes(work)==protocol['prepared_tasks'][trial['task']]['pristine_hashes']
        assert canonical(pilot.base.result_to_dict(result,bundle))==canonical(pilot.base.read(path/'trace.json'))
        rows.append({'trial':trial['id'],'official_loop_replayed':True,'requests':len(requests)})
    assert sorted(ids)==list(range(1,len(ids)+1))
    assert ledger['attempted_requests']==ledger['responses']==len(ids)
    assert ledger['accounting_complete'] and not ledger['failed']
    for key,value in totals.items(): assert ledger['reported_'+key]==value
    for mode,arm in summary['arms'].items():
        for key,value in arm.items(): assert sum(r[key] for r in summary['trials'] if r['mode']==mode)==value
    for task in protocol['tasks']:
        for repeat in (1,2):
            assert first[(task,repeat,'stock')]==first[(task,repeat,'flat')]==first[(task,repeat,'dynamic')]
    return {'status':'passed','trials':len(rows),'requests':len(ids),'totals':totals,
        'official_source_files':len(protocol['adapted_upstream_hashes']),
        'returned_models':sorted(models),'first_payloads_identical_across_arms':True,
        'arms':summary['arms'],'analysis':analysis(summary),'replays':rows,
        'model_calls_in_audit':0}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    result=run(a.run.resolve()); pilot.save(a.output.resolve(),result)
    print(json.dumps({k:v for k,v in result.items() if k!='replays'},ensure_ascii=False),flush=True)
