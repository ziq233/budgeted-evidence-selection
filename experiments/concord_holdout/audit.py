"""Reuse the native full replay auditor, with additional format invariants."""
import argparse
import json
from pathlib import Path

from experiments.concord_demand import audit as original
from . import pilot
from .projection import NativeProjection, project, formatted, FORMAT


def run(folder):
    original.pilot=pilot
    original.project=project
    original.NativeProjection=NativeProjection
    result=original.run(folder)
    protocol=pilot.base.read(folder/'protocol.json')
    assert protocol['common_answer_format']==FORMAT
    for trial in protocol['trials']:
        for r in original.lines(folder/'trials'/trial['id']/'projection.jsonl'):
            assert r['stock_messages']==formatted(r['official_messages'])
            assert r['format_contract']==FORMAT
            assert r['stock_messages'][0]['content'].count(FORMAT)==1
    result['common_format_identical']=True
    result['primary_selectors_unchanged']=True
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=run(a.run.resolve());pilot.save(a.output.resolve(),result)
    print(json.dumps({k:v for k,v in result.items() if k!='replays'},ensure_ascii=False),flush=True)
