"""Confirm numeric fields without ambiguous free-form mode labels."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import random
import re

from agentip.config import load_config
from .diagnostic import ROOT,read,save,sha,SYSTEM,STRUCTURED,verify
from .wire import Budget,request

SCHEMA=copy.deepcopy(STRUCTURED)
del SCHEMA['properties']['items']['items']['properties']['selected_mode']
SCHEMA['properties']['items']['items']['required'].remove('selected_mode')
INSTRUCTION=(' Include one items entry per numbered query observation, in query order. '
             'Report item, source, observed_load, threshold, high_band (load is at least threshold), '
             'and selected_value. Compute the final value from the three selected_value fields.')


def score(value,case):
    checks=[]
    for i,(actual,gold) in enumerate(zip(value['items'],case['evaluator']['conditions']),1):
        checks.append({'item':actual['item']==i,'source':actual['source']==gold['source'],
            'observed_load':actual['observed_load']==gold['observed_load'],
            'threshold':actual['threshold']==gold['public_threshold'],
            'high_band':actual['high_band']==(gold['observed_load']>=gold['public_threshold']),
            'selected_value':actual['selected_value']==gold['selected_value']})
    m=re.fullmatch(r'total_allocation=(\d+)',value['value'].strip())
    return {'correct':value['value'].strip()==case['evaluator']['answer'],
        'all_fields_correct':len(value['items'])==3 and all(all(c.values()) for c in checks),
        'sum_consistent':m is not None and int(m[1])==sum(i['selected_value'] for i in value['items']),
        'field_checks':checks,'answer':value['value'],'expected':case['evaluator']['answer']}


def prepare(output):
    previous=ROOT/'runs/concord-tree-binding-diagnostic-20261105-v2'
    old=read(previous/'protocol.json');verify(previous,old)
    trials=[]
    for t in read(previous/'prepared.json'):
        if t['arm']!='oracle_fields':continue
        t=copy.deepcopy(t);t['id']=t['case']['id']+'--numeric_fields_confirm';t['arm']='numeric_fields_confirm'
        t['schema']=SCHEMA;t['messages'][0]['content']=SYSTEM+INSTRUCTION;trials.append(t)
    random.Random(2026110573).shuffle(trials)
    output.mkdir(parents=True,exist_ok=False);save(output/'prepared.json',trials)
    hashes=dict(old['source_hashes']);hashes[str(Path(__file__).resolve().relative_to(ROOT))]=sha(__file__)
    protocol={**old,'source_hashes':hashes,'prepared_sha256':sha(output/'prepared.json'),
        'budget_guard':100000,'max_requests':12,'arms':['numeric_fields_confirm'],
        'scope':'Prospective schema clarification after mode-label exact-match diagnostic; same twelve oracle evidence sets, thinking false. Previous results remain unchanged.',
        'gate':'All twelve exact answers, numeric/source fields, and reported sums must pass before the algorithm benchmark.'}
    save(output/'protocol.json',protocol)
    print(json.dumps({'prepared':len(trials),'schema_revision':'Remove redundant free-form selected_mode; retain explicit high_band boolean and all source/numeric checks'}))


def run(output):
    cfg=load_config();p=read(output/'protocol.json');trials=read(output/'prepared.json');ph=sha(output/'protocol.json')
    def check():
        if sha(output/'protocol.json')!=ph:raise ValueError('Protocol changed')
        verify(output,p)
    check();budget=Budget(output,p['budget_guard'],p['max_requests']);done=[];t=None
    try:
        for t in trials:
            result,u=request(cfg,p,output/'trials'/t['id'],budget,t['messages'],t['schema'],False,check)
            m={'id':t['id'],'case':t['case']['id'],'result':result,**score(result,t['case']),**u}
            save(output/'trials'/t['id']/'metrics.json',m);done.append(m)
            print(json.dumps({'completed':len(done),'correct':m['correct'],'fields':m['all_fields_correct'],'sum':m['sum_consistent']}),flush=True)
        passed=all(m['correct'] and m['all_fields_correct'] and m['sum_consistent'] for m in done) and len(done)==12
        save(output/'summary.json',{'status':'completed','gate_passed':passed,'trials':done,
            'total_tokens':sum(m['total_tokens'] for m in done)})
        print(json.dumps({'status':'completed','gate_passed':passed,'total_tokens':budget.used}),flush=True)
    except Exception as exc:
        reason=cfg.redact(str(exc))
        if not budget.failed:budget.stop(reason)
        save(output/'failure.json',{'failure':reason,'trial':None if t is None else t['id'],'completed':done})
        raise RuntimeError(reason) from None


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'));parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();(prepare if args.action=='prepare' else run)(args.output)
