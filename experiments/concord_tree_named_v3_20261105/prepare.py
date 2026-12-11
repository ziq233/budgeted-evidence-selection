"""Freeze the same 64 trials and identical inputs under a named-tool protocol."""
import argparse
import json
from pathlib import Path
from agentip.config import load_config
from .live import ROOT, save, sha
from .transport import TOOL_CHOICE
from experiments.concord_tree_synthetic_20261105.screen import verify_official


def run(output):
    old=ROOT/'runs/concord-tree-synthetic-20261105-v1'
    screen=json.loads((old/'screen-protocol.json').read_text())
    prior=json.loads((old/'protocol.json').read_text())
    for name,h in screen['source_hashes'].items():
        if sha(ROOT/name)!=h:raise ValueError('Prior experiment source changed: '+name)
    probe=ROOT/'runs/concord-tree-named-tool-probe-20261105-v1'
    if json.loads((probe/'summary.json').read_text())['status']!='passed':raise ValueError('Named tool probe incomplete')
    output.mkdir(parents=True,exist_ok=False)
    for name in ('prepared.json','fixtures.json','screen-protocol.json','screen-summary.json','rows.json'):
        with (output/name).open('xb') as f:f.write((old/name).read_bytes())
        if sha(output/name)!=sha(old/name):raise ValueError('Input copy mismatch')
    c=load_config();c.require_model()
    hashes=dict(screen['source_hashes'])
    hashes.update({str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')})
    protocol={**prior,'model':c.model,'base_url':c.base_url,'tool_choice':TOOL_CHOICE,
        'budget_guard':600000,'max_requests':256,'source_hashes':hashes,
        'official':verify_official(),'prepared_sha256':sha(output/'prepared.json'),
        'screen_protocol_sha256':sha(output/'screen-protocol.json'),
        'rerun_reason':'User-authorized protocol correction and complete new batch; no continuation of failed ledger and no selective retry.',
        'parent_run':str(old.relative_to(ROOT)),'parent_protocol_sha256':sha(old/'protocol.json'),
        'wire_change':'Force named next_action; accept stop or tool_calls terminal marker only with exactly one valid structured action; keep raw finish reason unchanged.',
        'accepted_finish_reasons':['stop','tool_calls'],
        'parser_correction_evidence':'runs/concord-tree-synthetic-required-20261105-v2/failure.json',
        'unchanged':'Exact prepared inputs, 64 trial identities/order, two repeats, model settings, retrieval policies, 4-call cap, strict answer scoring.',
        'budget_note':'600000 token guard frozen before model batch; 64 trials maximum, 256 requests maximum; actual usage reported separately from protocol probe.',
        'probe_summary_sha256':sha(probe/'summary.json'),
        'stability_criteria':'Report both repeats and all cells; within-cell support requires both repeats correct and lower full continuation tokens vs control. No independent generalization claim from 2 repeats/1 generator seed.'}
    if prior['model']!=c.model or prior['base_url']!=c.base_url:raise ValueError('Provider changed')
    save(output/'protocol.json',protocol)
    for name,h in hashes.items():
        if sha(ROOT/name)!=h:raise ValueError('Source changed while freezing')
        path=output/'code_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:f.write((ROOT/name).read_bytes())
    print(json.dumps({'status':'prepared','trials':len(protocol['trials']),'budget_guard':600000,'inputs_identical_to_v1':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)
