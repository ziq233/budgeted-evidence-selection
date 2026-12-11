"""A new strict JSON Schema wire contract; never reinterpret tool text.

This is an explicitly selected experimental protocol, not a fallback inside
the frozen named-tool runner. Errors latch the whole batch and never retry.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
from urllib.request import Request, build_opener
from urllib.error import HTTPError

from agentip.model import NoRedirect
from experiments.concord_migration.transport import Budget, canonical, _append, _strict_json, strict_usage


def validate(value, schema, path='$'):
    kind=schema['type']
    valid={'object':type(value) is dict,'array':type(value) is list,
           'string':type(value) is str,'integer':type(value) is int,
           'boolean':type(value) is bool,'null':value is None}
    if not any(valid[k] for k in (kind if isinstance(kind,list) else [kind])):
        raise ValueError('Schema type violation at '+path)
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError('Schema enum violation at '+path)
    if type(value) is dict:
        required=set(schema['required']); allowed=set(schema['properties'])
        if not required<=set(value) or (not schema['additionalProperties'] and not set(value)<=allowed):
            raise ValueError('Schema object keys violation at '+path)
        for key,item in value.items():validate(item,schema['properties'][key],path+'.'+key)
    elif type(value) is list:
        if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',10**9):
            raise ValueError('Schema array size violation at '+path)
        for i,item in enumerate(value):validate(item,schema['items'],path+'['+str(i)+']')
    elif type(value) is str:
        if not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',10**9):
            raise ValueError('Schema text size violation at '+path)
    elif type(value) is int:
        if not schema.get('minimum',-10**30)<=value<=schema.get('maximum',10**30):
            raise ValueError('Schema integer range violation at '+path)


def parse(body,schema):
    if not isinstance(body,dict) or not isinstance(body.get('choices'),list) or len(body['choices'])!=1:
        raise ValueError('Expected exactly one response choice')
    choice=body['choices'][0];message=choice.get('message')
    if choice.get('finish_reason')!='stop' or not isinstance(message,dict) or message.get('role')!='assistant':
        raise ValueError('Incomplete or invalid assistant response')
    if message.get('tool_calls') or not isinstance(message.get('content'),str):
        raise ValueError('Expected schema JSON content, not tool calls')
    value=_strict_json(message['content']);validate(value,schema)
    return value


def request(config,protocol,trial_dir,budget,messages,schema,thinking,before_request):
    if budget.failed:raise RuntimeError('Batch stopped; no retries')
    trial_dir=Path(trial_dir);trial_dir.mkdir(parents=True,exist_ok=False)
    try:
        before_request()
        if config.model!=protocol['model'] or config.base_url!=protocol['base_url']:
            raise ValueError('Model or endpoint changed after freeze')
        if type(thinking) is not bool:raise ValueError('Thinking choice must be explicit')
        payload={'model':config.model,'messages':messages,'temperature':0,'stream':False,
                 'enable_thinking':thinking,
                 'response_format':{'type':'json_schema','json_schema':{
                     'name':'research_action','strict':True,'schema':schema}}}
        # The documented schema mode should not be truncated with max_tokens.
        # A small explicit thinking budget bounds the reasoning-enabled arm.
        if thinking:payload['thinking_budget']=2048
        raw=canonical(payload)
        if config.api_key.encode() in raw:raise ValueError('Credential found in request')
        if budget.attempts>=budget.max_requests or budget.used+len(raw)+16384>budget.max_tokens:
            raise ValueError('Frozen batch budget reached before request')
        budget.attempts+=1;budget.persist()
        _append(trial_dir/'requests.jsonl',{'request_number':budget.attempts,
            'payload':payload,'payload_sha256':hashlib.sha256(raw).hexdigest(),'serialized_bytes':len(raw)})
        req=Request(config.base_url.rstrip('/')+'/chat/completions',data=raw,
                    headers={'Content-Type':'application/json','Authorization':'Bearer '+config.api_key},method='POST')
        start=time.perf_counter()
        with build_opener(NoRedirect()).open(req,timeout=config.timeout_seconds) as response:
            received=response.read()
        budget.responses+=1;budget.persist()
        text=config.redact(received.decode('utf-8'))
        _append(trial_dir/'responses.jsonl',{'request_number':budget.attempts,
            'raw_response':text,'raw_response_sha256':hashlib.sha256(received).hexdigest(),
            'raw_response_bytes':len(received),'elapsed_seconds':time.perf_counter()-start})
        body=_strict_json(text);cached=strict_usage(body.get('usage'))
        u=body['usage'];budget.prompt_tokens+=u['prompt_tokens'];budget.completion_tokens+=u['completion_tokens']
        budget.cached_tokens+=cached;budget.used+=u['total_tokens'];budget.persist()
        result=parse(body,schema)
        if budget.used>budget.max_tokens:raise RuntimeError('Reported usage exceeds frozen budget')
        return result,{'prompt_tokens':u['prompt_tokens'],'completion_tokens':u['completion_tokens'],
            'total_tokens':u['total_tokens'],'cached_tokens':cached}
    except Exception as exc:
        reason=config.redact(type(exc).__name__+': '+str(exc))
        if isinstance(exc,HTTPError):
            reason+='; response='+config.redact(exc.read().decode('utf-8',errors='replace'))
        _append(trial_dir/'errors.jsonl',{'error':reason})
        budget.stop(reason)
        raise RuntimeError(reason) from None
