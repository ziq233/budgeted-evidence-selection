"""Reconcile actual billing, decode wire evidence, replay the official agent."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from . import pilot
from .projection import project, decode_texts, GUIDE, canonical, NativeProjection
from experiments.concord_migration.transport import strict_usage, _parse_message
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def differences(a, b, path=''):
    if type(a) != type(b): return [path+': type differs']
    if isinstance(a, dict):
        if a.keys() != b.keys(): return [path+': keys differ']
        return [d for k in a for d in differences(a[k],b[k],path+'.'+str(k))]
    if isinstance(a, list):
        if len(a) != len(b): return [path+': length differs']
        return [d for i,(x,y) in enumerate(zip(a,b)) for d in differences(x,y,path+f'[{i}]')]
    return [] if a==b else [path+': '+repr(a)[:120]+' != '+repr(b)[:120]]


def run(folder):
    protocol = pilot.base.read(folder/'protocol.json')
    summary = pilot.base.read(folder/'summary.json')
    ledger = pilot.base.read(folder/'usage.json')
    pilot.check(folder, protocol)
    config = pilot.load_config()
    replay_root = Path(tempfile.mkdtemp(prefix='audit-replay-', dir=folder))
    for name, digest in protocol['source_hashes'].items():
        assert pilot.base.sha(folder/'code_snapshot'/name) == digest
    totals = dict.fromkeys(['prompt_tokens','completion_tokens','total_tokens','cached_tokens'],0)
    ids, models, rows, first_payloads = [], set(), [], {}
    for trial in protocol['trials']:
        path = folder/'trials'/trial['id']
        requests, responses, projections = [lines(path/name) for name in
            ['requests.jsonl','responses.jsonl','projection.jsonl']]
        metrics = pilot.base.read(path/'metrics.json')
        assert metrics == next(r for r in summary['trials'] if r['id']==trial['id'])
        assert len(requests) == len(responses) == len(projections) == metrics['requests']
        first_payloads[(trial['task'],trial['mode'])] = requests[0]['payload']
        subtotal = dict.fromkeys(totals,0)
        for request,response,projection in zip(requests,responses,projections):
            payload = canonical(request['payload'])
            assert hashlib.sha256(payload).hexdigest() == request['payload_sha256']
            assert config.api_key.encode() not in payload
            assert request['payload']['model'] == protocol['model']
            assert request['request_number'] == response['request_number']
            assert json.loads(response['raw_response']) == response['response']
            assert hashlib.sha256(response['raw_response'].encode()).hexdigest() == response['raw_response_sha256']
            assert request['payload']['messages'] == projection['sent_messages']
            for name in ['stock','sent']:
                assert hashlib.sha256(canonical(projection[name+'_messages'])).hexdigest() == projection[name+'_sha256']
            parts = {int(k):v for k,v in projection['observation_parts'].items()}
            projected, stats = project(projection['stock_messages'], parts, 'tree')
            flat, _ = project(projection['stock_messages'], parts, 'flat')
            assert flat == projected and stats == projection['statistics']
            expected = projection['stock_messages'] if trial['mode']=='stock' else projected
            assert expected == projection['sent_messages']
            texts = [m.get('content') or '' for m in projected]
            if stats['active']:
                assert texts[0].endswith(GUIDE); texts[0] = texts[0][:-len(GUIDE)]
            assert decode_texts(texts) == [m.get('content') or '' for m in projection['stock_messages']]
            body = response['response']; models.add(body['model'])
            cached = strict_usage(body['usage']); ids.append(request['request_number'])
            for key in totals:
                value = cached if key=='cached_tokens' else body['usage'][key]
                totals[key] += value; subtotal[key] += value
        for key,value in subtotal.items(): assert metrics[key] == value
        # Re-execute the unchanged official loop, tools and race against every
        # recorded model action. Actual network is unavailable in this provider.
        work = replay_root/trial['id']
        shutil.copytree(folder/'fixtures'/trial['task']/'pristine', work)
        bundle = pilot.base.load_hotpot_instance(work)
        race = pilot.base.RaceController(pilot.base.load_race_patches(pilot.BENCH/'patch_candidate_augmented.json',trial['task']),delay_steps=0)
        race.apply_a_side_mutations(bundle.runtime)
        replayed = []
        hook = NativeProjection(pilot.OFFICIAL_PROJECT, trial['mode'], replayed.append)
        class RecordedProvider:
            cursor = 0
            def chat(self, messages, tools):
                expected = requests[self.cursor]['payload']
                assert messages == expected['messages'] and tools == expected['tools']
                normalized_replay = json.loads(canonical(replayed[-1]))
                if normalized_replay != projections[self.cursor]:
                    diff = differences(normalized_replay, projections[self.cursor])
                    raise ValueError(trial['id']+' request '+str(self.cursor+1)+' projection differs: '+str(diff[:12]))
                body = responses[self.cursor]['response']
                calls, content, finish = _parse_message(body,tools)
                self.cursor += 1
                return LLMResponse(content=content, tool_calls=[ToolCall(**c) for c in calls],
                    finish_reason=finish, usage=TokenUsage(body['usage']['prompt_tokens'],
                    body['usage']['completion_tokens'],body['usage']['total_tokens']))
        provider = RecordedProvider()
        assert pilot.loop.block_context_messages is pilot.OFFICIAL_PROJECT
        pilot.loop.block_context_messages = hook
        try:
            result = pilot.base.run_instance(bundle,provider,policy='block_context',max_events=30,race_controller=race)
        finally:
            pilot.loop.block_context_messages = pilot.OFFICIAL_PROJECT
        assert result.final_answer == metrics['answer']
        assert result.llm_call_count == provider.cursor == len(requests)
        assert result.stop_reason == metrics['stop_reason'] == 'answer'
        assert result.resend_answer_count == metrics['resend_answer_count']
        assert asdict(result.token_usage)['total_tokens'] == metrics['total_tokens']
        assert pilot.base.exact_match(result.final_answer,bundle.gold_answer) == metrics['exact_match']
        assert pilot.base.token_f1(result.final_answer,bundle.gold_answer) == metrics['token_f1']
        assert pilot.base.tree_hashes(work) == protocol['prepared_tasks'][trial['task']]['pristine_hashes']
        trace = pilot.base.result_to_dict(result,bundle)
        assert canonical(trace) == canonical(pilot.base.read(path/'trace.json'))
        rows.append({'trial':trial['id'],'official_loop_replayed':True,
            'wire_requests_reconciled':len(requests),'exact_reconstruction':True})
    assert sorted(ids) == list(range(1,len(ids)+1))
    assert ledger['attempted_requests'] == ledger['responses'] == len(ids)
    assert ledger['accounting_complete'] and not ledger['failed']
    for key,value in totals.items(): assert ledger['reported_'+key] == value
    for mode,arm in summary['arms'].items():
        selected = [r for r in summary['trials'] if r['mode']==mode]
        for key,value in arm.items(): assert sum(r[key] for r in selected) == value
    stock, tree = summary['arms']['stock'], summary['arms']['tree']
    return {'status':'passed','requests':len(ids),'trial_count':len(rows),'usage':totals,
        'returned_models':sorted(models),'official_source_files':len(protocol['adapted_upstream_hashes']),
        'official_commit':protocol['upstream_commit'], 'source_snapshots':len(protocol['source_hashes']),
        'initial_payload_identical':{task:first_payloads[(task,'stock')]==first_payloads[(task,'tree')] for task in protocol['tasks']},
        'tree_total_change_percent':100*(tree['total_tokens']/stock['total_tokens']-1),
        'tree_uncached_input_change_percent':100*(tree['uncached_prompt_tokens']/stock['uncached_prompt_tokens']-1),
        'arms':summary['arms'],'replays':rows,
        'interpretation':'Direct official-Concord comparison; flat equivalence and decoder checks are offline, not independent model repeats. No new API calls in audit.'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=run(args.run.resolve())
    pilot.save(args.output.resolve(),result)
    print(json.dumps(result,ensure_ascii=False))
