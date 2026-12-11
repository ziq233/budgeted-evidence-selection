"""Offline metamorphic audit: grading metadata cannot influence model input."""
import argparse
import json
from pathlib import Path
import shutil

from . import pilot as p
from .projection import NativeProjection
from experiments.concord_migration.transport import canonical
from experiments.concord_demand.matched import lines,response


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    parent=p.ROOT/'runs/concord-demand-three-arm-20261023'
    task='hotpotqa-05';old=parent/'trials'/(task+'--r1--stock')
    recorded=lines(old/'responses.jsonl')
    comparisons=[]
    for mode in ('stock','flat','tree','recent','tree_protect'):
        prompts=[]
        for tag in ('A','B'):
            work=output/(mode+'--'+tag)/'workspace'
            shutil.copytree(parent/'fixtures'/task/'pristine',work)
            taskfile=work/'task.json';metadata=p.base.read(taskfile)
            canary='GRADING_ONLY_CANARY_'+tag+'_7139546280'
            metadata['answer']=canary
            metadata['supporting_facts']=[canary]
            taskfile.write_bytes(canonical(metadata)+b'\n')
            bundle=p.base.load_hotpot_instance(work)
            bundle.gold_answer=canary
            bundle.metadata={'gold_answer':canary,'supporting_facts':[canary]}
            # The original adapter indexes corpus documents only, not task.json.
            assert bundle.adapter.glob('task.json')==[]
            assert bundle.adapter.grep('GRADING_ONLY_CANARY')==[]
            try:
                bundle.adapter.read_text('task.json')
            except (ValueError,FileNotFoundError):
                pass
            else:
                raise AssertionError('Grading file is accessible through original read_file')
            race=p.base.RaceController(p.base.load_race_patches(p.BENCH/'patch_candidate_augmented.json',task),delay_steps=0)
            race.apply_a_side_mutations(bundle.runtime)
            records=[]
            class Replay:
                cursor=0
                def chat(self,messages,tools):
                    assert canary.encode() not in canonical({'messages':messages,'tools':tools})
                    r=response(recorded[self.cursor],tools);self.cursor+=1
                    return r
            replay=Replay();hook=NativeProjection(p.OFFICIAL_PROJECT,mode,records.append)
            assert p.loop.block_context_messages is p.OFFICIAL_PROJECT
            p.loop.block_context_messages=hook
            try:
                result=p.base.run_instance(bundle,replay,policy='block_context',max_events=30,race_controller=race)
            finally:
                p.loop.block_context_messages=p.OFFICIAL_PROJECT
            assert replay.cursor==len(recorded)
            assert result.stop_reason=='answer'
            assert canary.encode() not in canonical(records)
            prompts.append(records)
            p.save(work.parent/'projections.json',records)
        assert canonical(prompts[0])==canonical(prompts[1])
        comparisons.append({'mode':mode,'requests_each':len(recorded),'all_model_inputs_identical':True,
            'grading_file_read_blocked':True,'canary_absent_from_messages_and_tools':True})
    result={'status':'passed_offline','model_calls':0,'comparisons':comparisons,
        'scope':'Metamorphic evidence about the tested native harness; does not assert that future adapters are safe without testing.'}
    p.save(output/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p0=argparse.ArgumentParser();p0.add_argument('--output',type=Path,required=True);args=p0.parse_args()
    run(args.output.resolve())
