"""Native replay and accounting, comparing persisted JSON values correctly.

The frozen pilot's first audit compared serialized int-key maps to str-key maps.
JSON turns all object keys into strings; compare their JSON values, not the
incidental lexical sort order of those keys. Exact wire messages remain checked.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from . import pilot as p


def run(output):
    protocol=p.base.read(output/'protocol.json');p.check(output,protocol)
    summary=p.base.read(output/'summary.json')
    root=output/'verified-native-replay';root.mkdir(exist_ok=False)
    sums=dict.fromkeys(('prompt_tokens','completion_tokens','total_tokens','cached_tokens'),0)
    count=0;differences=0
    for trial in protocol['trials']:
        folder=output/'trials'/trial['id'];metrics=p.base.read(folder/'metrics.json')
        req=p.lines(folder/'requests.jsonl');res=p.lines(folder/'responses.jsonl');pro=p.lines(folder/'projection.jsonl')
        fork=0;prefix_req=[];prefix_res=[]
        if 'forks' in protocol:
            f=protocol['forks'][trial['task']];fork=f['fork'];old=Path(f['folder'])
            assert p.base.sha(old/'requests.jsonl')==f['requests_sha256']
            assert p.base.sha(old/'responses.jsonl')==f['responses_sha256']
            prefix_req=p.lines(old/'requests.jsonl')[:fork];prefix_res=p.lines(old/'responses.jsonl')[:fork]
        assert len(req)==len(res)==len(pro)-fork
        subtotals=dict.fromkeys(sums,0)
        for a,b,c in zip(req,res,pro[fork:],strict=True):
            assert a['payload']['messages']==c['sent_messages']
            assert hashlib.sha256(p.canonical(a['payload'])).hexdigest()==a['payload_sha256']
            parts={int(k):v for k,v in c['observation_parts'].items()}
            sent,stats=p.project(c['stock_messages'],parts,trial['mode'])
            assert sent==c['sent_messages'] and json.loads(p.canonical(stats))==c['statistics']
            for key in subtotals:
                subtotals[key]+=b['response']['usage']['prompt_tokens_details']['cached_tokens'] if key=='cached_tokens' else b['response']['usage'][key]
            count+=1;differences+=not c['span_flat_tree_same']
        assert subtotals['total_tokens']==metrics['new_tokens' if fork else 'total_tokens']
        if not fork:
            for key in subtotals:assert subtotals[key]==metrics[key]
        for key in sums:sums[key]+=subtotals[key]
        all_req=prefix_req+req;all_res=prefix_res+res
        work=root/trial['id'];shutil.copytree(output/'fixtures'/trial['task']/'pristine',work)
        bundle=p.base.load_hotpot_instance(work)
        race=p.BoundaryRestore([p.RacePatch.from_mapping(x) for x in protocol['prepared_tasks'][trial['task']]['patches']])
        race.apply_a_side_mutations(bundle.runtime);records=[]
        class Replay:
            cursor=0
            def chat(self,messages,tools):
                i=self.cursor;self.cursor+=1
                assert messages==all_req[i]['payload']['messages']
                assert tools==all_req[i]['payload']['tools']
                assert json.loads(p.canonical(records[-1]))==pro[i]
                return p.response(all_res[i],tools)
        replay=Replay();assert p.loop.block_context_messages is p.OFFICIAL
        p.loop.block_context_messages=p.NativeProjection(p.OFFICIAL,trial['mode'],records.append)
        try:result=p.base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
        finally:p.loop.block_context_messages=p.OFFICIAL
        assert replay.cursor==len(all_req)==metrics['requests']
        assert json.loads(p.canonical(p.base.result_to_dict(result,bundle)))==p.base.read(folder/'trace.json')
        p.base.check_hashes(work,protocol['prepared_tasks'][trial['task']]['pristine_hashes'])
    ledger=summary['usage']
    for key in sums:assert sums[key]==ledger['reported_'+key]
    assert count==ledger['attempted_requests']==ledger['responses']
    pairs={(r['task'],r.get('repeat',1),r['mode']):r for r in summary['trials']}
    losses={m:[{'task':t,'repeat':r} for (t,r,mode),v in pairs.items() if mode=='stock' and v['exact_match'] and not pairs[t,r,m]['exact_match']] for m in p.MODES}
    repeats={r:{m:sum(v['total_tokens'] for v in summary['trials'] if v.get('repeat',1)==r and v['mode']==m) for m in p.MODES} for r in (1,2)}
    report={'status':'passed','auditor_sha256':p.base.sha(Path(__file__)),
        'native_trials_replayed':len(protocol['trials']),'new_requests_checked':count,
        'usage':sums,'paired_exact_match_losses_vs_stock':losses,'repeat_tokens':repeats,
        'same_history_span_flat_tree_differences_in_new_requests':differences,'model_calls_in_audit':0,
        'comparison':'Exact wire payloads, parsed JSON projection values, raw usage, native loop/tool/race replay, final trace/workspace and frozen source hashes.'}
    p.save(output/'audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output.resolve())
