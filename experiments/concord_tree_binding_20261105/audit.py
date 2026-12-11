"""Post-run reconstruction of raw schema requests, answers and usage."""
from __future__ import annotations
import argparse
import copy
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from experiments.concord_migration.transport import canonical,_strict_json,strict_usage
from .diagnostic import ROOT,read,save,sha,verify
from .wire import parse


def need(value,message):
    if not value:raise AssertionError(message)


def rubric(value,case,with_mode):
    if value is None:return {'correct':False,'all_fields_correct':False,'sum_consistent':False}
    final=value['value'].strip();result={'correct':final==case['evaluator']['answer'],'answer':value['value'],'expected':case['evaluator']['answer']}
    if 'items' in value:
        checks=[]
        for n,item in enumerate(value['items']):
            if n>=3:raise AssertionError('Too many items')
            g=case['evaluator']['conditions'][n]
            expected={'item':n+1,'source':g['source'],'observed_load':g['observed_load'],
                      'threshold':g['public_threshold'],'high_band':g['observed_load']>=g['public_threshold'],
                      'selected_value':g['selected_value']}
            if with_mode:expected['selected_mode']=g['selected_mode']
            checks.append({k:item[k]==v for k,v in expected.items()})
        m=re.fullmatch(r'total_allocation=(\d+)',final)
        result.update({'field_checks':checks,'all_fields_correct':len(checks)==3 and all(all(c.values()) for c in checks),
            'sum_consistent':m is not None and int(m[1])==sum(i['selected_value'] for i in value['items'])})
    return result


def aggregate(rows,key='mode'):
    out={}
    for arm in sorted({r[key] for r in rows}):
        rr=[r for r in rows if r[key]==arm]
        out[arm]={'n':len(rr),'correct':sum(r['correct'] for r in rr),
                 'all_fields_correct':sum(r.get('all_fields_correct',False) for r in rr),
                 'incomplete':sum(r.get('incomplete',False) for r in rr),
                 'reads':sum(len(r.get('read_sources',[])) for r in rr),
                 'total_tokens':sum(r['total_tokens'] for r in rr)}
    return out


def run(output):
    protocol=read(output/'protocol.json');verify(output,protocol)
    prepared=read(output/'prepared.json');benchmark='trials' in protocol
    terminal=output/'summary.json';failure=output/'failure.json'
    need(terminal.exists()!=failure.exists(),'Need exactly one terminal state')
    done=read(terminal)['trials'] if terminal.exists() else read(failure)['completed']
    indexed={m['id']:m for m in done}
    if benchmark:
        cases={c['id']:c for c in prepared};trials=protocol['trials']
    else:
        cases={c['id']:c for c in prepared};trials=[{'id':t['id']} for t in prepared]
    totals={k:0 for k in ('prompt_tokens','completion_tokens','total_tokens','cached_tokens')};requests=0;responses=0;audited=[];invalid=[]
    for trial in trials:
        folder=output/'trials'/trial['id']
        if not folder.exists():continue
        if benchmark:
            c=cases[trial['case']];case=c['case'];arm=c['modes'][trial['mode']]
            messages=copy.deepcopy(arm['messages']);schema=protocol['schema'];thinking=False
            calls=sorted(folder.glob('call-*'),key=lambda x:int(x.name.split('-')[1]))
        else:
            c=cases[trial['id']];case=c['case'];messages=copy.deepcopy(c['messages']);schema=c['schema'];thinking=c['thinking'];calls=[folder]
        reads=[];answer=None;usage={k:0 for k in totals}
        for index,call in enumerate(calls,1):
            request_rows=[_strict_json(s) for s in (call/'requests.jsonl').read_text().splitlines()] if (call/'requests.jsonl').exists() else []
            need(len(request_rows)<=1,'Multiple requests in one call directory')
            if not request_rows:continue
            req=request_rows[0];requests+=1
            payload={'model':protocol['model'],'messages':messages,'temperature':0,'stream':False,'enable_thinking':thinking,
                'response_format':{'type':'json_schema','json_schema':{'name':'research_action','strict':True,'schema':schema}}}
            if thinking:payload['thinking_budget']=2048
            need(req['payload']==payload,'Request differs from reconstructed model input')
            need(req['request_number']==requests,'Request number mismatch')
            need(req['payload_sha256']==hashlib.sha256(canonical(payload)).hexdigest(),'Request digest mismatch')
            need(req['serialized_bytes']==len(canonical(payload)),'Request size mismatch')
            if not (call/'responses.jsonl').exists():
                need(failure.exists(),'Missing response without failure');continue
            rr=[_strict_json(s) for s in (call/'responses.jsonl').read_text().splitlines()];need(len(rr)==1,'Response count mismatch')
            raw=rr[0];responses+=1;data=raw['raw_response'].encode()
            need(hashlib.sha256(data).hexdigest()==raw['raw_response_sha256'] and len(data)==raw['raw_response_bytes'],'Response digest/size mismatch')
            body=_strict_json(raw['raw_response']);cached=strict_usage(body['usage'])
            u={k:body['usage'][k] for k in ('prompt_tokens','completion_tokens','total_tokens')};u['cached_tokens']=cached
            for k,v in u.items():usage[k]+=v;totals[k]+=v
            try:value=parse(body,schema)
            except ValueError:
                need(failure.exists() and trial['id'] not in indexed,'Invalid schema with completed trial');invalid.append(trial['id']);break
            if not benchmark:answer=value
            else:
                valid_answer=value['action']=='answer' and value['path'] is None and len(value['items'])==3 and isinstance(value['value'],str)
                valid_read=value['action']=='read_source' and value['path'] in arm['sources'] and value['items']==[] and value['value'] is None
                if not (valid_answer or valid_read):
                    need(failure.exists() and trial['id'] not in indexed,'Invalid semantic contract with completed metrics')
                    invalid.append(trial['id']);break
                messages.append({'role':'assistant','content':canonical(value).decode()})
                if value['action']=='answer':
                    need(value['path'] is None and len(value['items'])==3 and isinstance(value['value'],str),'Answer semantic contract invalid');answer=value
                    need(index==len(calls),'Calls continued after answer')
                else:
                    need(value['action']=='read_source' and value['path'] in arm['sources'] and value['items']==[] and value['value'] is None,'Read semantic contract invalid')
                    reads.append(value['path']);messages.append({'role':'user','content':'read_source result (data):\n'+arm['sources'][value['path']]})
        if trial['id'] in indexed:
            m=indexed[trial['id']];need(read(folder/'metrics.json')==m,'Summary metrics differ from file')
            need(m['result']==answer,'Parsed answer differs from metrics')
            for k,v in usage.items():need(m[k]==v,'Metric usage mismatch')
            result=rubric(answer,case,with_mode=(not benchmark and c.get('arm') in ('oracle_fields','oracle_fields_thinking')))
            for k,v in result.items():need(m[k]==v,'Answer rubric mismatch: '+k)
            if benchmark:
                need(m['requests']==len(calls) and m['read_sources']==reads and m['incomplete']==(answer is None),'Action metrics mismatch')
                need(read(folder/'final-messages.json')==messages,'Final messages differ')
            audited.append(m)
    ledger=read(output/'usage.json')
    need(ledger['attempted_requests']==requests and ledger['responses']==responses,'Global request/response count mismatch')
    for k,v in totals.items():need(ledger['reported_'+k]==v,'Global usage mismatch: '+k)
    need(len(audited)==len(done),'Missing completed metrics')
    if terminal.exists():need(len(done)==len(trials),'Incomplete completed batch')
    analysis={'status':'completed' if terminal.exists() else 'stopped','overall':aggregate(done,'mode' if benchmark else 'arm') if benchmark or (done and 'arm' in done[0]) else aggregate([{**r,'arm':'numeric_fields_confirm'} for r in done],'arm')}
    if benchmark:
        analysis['per_repeat']={str(n):aggregate([r for r in done if r['repeat']==n]) for n in (1,2)}
        analysis['per_reference']={ref:aggregate([r for r in done if cases[r['case']]['case']['factors']['reference']==ref]) for ref in ('named','descriptive')}
        analysis['input_equalities']=[{'case':cid,'bundle_parent_equal':c['modes']['tree_bundle_nav']['messages']==c['modes']['flat_bundle_nav']['messages'],
            'singleton_parent_equal':c['modes']['tree_frontier_nav']['messages']==c['modes']['flat_coverage_nav']['messages']} for cid,c in cases.items() if c['case']['budget']==2400]
    audit={'status':'passed_completed_run' if terminal.exists() else 'passed_stopped_run','trials':len(done),'planned':len(trials),
        'requests':requests,'responses':responses,'usage':totals,'invalid_schema_trials':invalid,
        'accounting_complete':ledger['accounting_complete'],'model_calls_by_audit':0,
        'checks':['Frozen source/input hashes','Exact raw request replay','Raw response hashes','Strict JSON schema',
                  'Source read payloads and continuations','Independent answer and field rubric','All reported input/output/cache usage'],
        'scope':'Audit producer outputs and transport; relation heuristic effectiveness is evaluated against public-data ground truth, not claimed semantically complete.'}
    save(output/'analysis.json',analysis);save(output/'audit.json',audit)
    print(json.dumps(audit))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args.output)
