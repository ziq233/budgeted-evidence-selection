"""Three-call live named-tool check, separate from experiment outcomes."""
import argparse
import json
from pathlib import Path
from agentip.config import load_config
from .live import ROOT, TOOLS, CONTRACT, decode_action, save, sha
from .transport import RequiredProvider, Budget, TOOL_CHOICE, canonical


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    c=load_config();c.require_model()
    paths=[Path(__file__),Path(__file__).with_name('transport.py'),Path(__file__).with_name('live.py'),
           ROOT/'experiments/concord_migration/transport.py',ROOT/'agentip/config.py',ROOT/'agentip/model.py']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    protocol={'model':c.model,'base_url':c.base_url,'budget_guard':16000,'max_requests':3,
              'max_requests_per_trial':40,'max_response_tokens':1200,'tool_choice':TOOL_CHOICE,
              'source_hashes':hashes,'purpose':'Known answer and read-then-answer wire protocol checks; not benchmark scores'}
    save(output/'protocol.json',protocol)
    budget=Budget(output,16000,3)
    def check():
        for name,h in hashes.items():
            if sha(ROOT/name)!=h:raise ValueError('Probe source changed')
    try:
        provider=RequiredProvider(c,protocol,output/'known-answer',budget,check)
        msg=[{'role':'system','content':'Follow the requested response format.'+CONTRACT},
             {'role':'user','content':'The reference code is K731. Return exactly the code.'}]
        response=provider.chat(msg,tools=TOOLS);call=response.tool_calls[0]
        if decode_action(call)!='answer' or call.arguments['value']!='K731':raise ValueError('Known-answer named tool probe failed')
        provider=RequiredProvider(c,protocol,output/'read-answer',budget,check)
        msg=[{'role':'system','content':'Read the source before reporting its code; do not invent contents.'+CONTRACT},
             {'role':'user','content':'What verification code is in archive/check.txt? Return exactly the code. The file contents are not yet present.'}]
        response=provider.chat(msg,tools=TOOLS);call=response.tool_calls[0]
        if decode_action(call)!='read_source' or call.arguments['path']!='archive/check.txt':raise ValueError('Read-action named tool probe failed')
        msg.append({'role':'assistant','content':response.content or None,'tool_calls':[{'id':call.id,'type':'function','function':{'name':call.name,'arguments':canonical(call.arguments).decode()}}]})
        msg.append({'role':'tool','name':'next_action','tool_call_id':call.id,'content':'verification_code=R428'})
        response=provider.chat(msg,tools=TOOLS);call=response.tool_calls[0]
        if decode_action(call)!='answer' or call.arguments['value']!='R428':raise ValueError('Read-then-answer named tool probe failed')
        result={'status':'passed','checks':['known-answer','read-source','answer-after-read'],
                'usage':json.loads((output/'usage.json').read_text()),'tool_choice':TOOL_CHOICE}
        save(output/'summary.json',result)
        print(json.dumps({'status':'passed','requests':budget.responses,'tokens':budget.used}),flush=True)
    except Exception as e:
        reason=c.redact(type(e).__name__+': '+str(e))
        if not budget.failed:budget.stop(reason)
        save(output/'failure.json',{'failure':reason})
        raise RuntimeError(reason) from None


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)
