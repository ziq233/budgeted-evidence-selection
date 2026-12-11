"""Independent closed-corpus protocol after diagnosing fullwiki tool-scope mismatch.

No change to the already frozen refresh algorithm, prompts, tools, model or
failed experiment. New IDs exclude both the original40 and the failed pilot4.
"""
import argparse
from dataclasses import asdict
import hashlib
import itertools
from pathlib import Path
import shutil
import json

from . import pilot
from .pilot import base, prior, ROOT, BENCH, BoundaryRestore, patches_for, save, MODES, FORMAT
from agentip.config import load_config
from qa_agent.adapters.hotpot import HotpotAdapter

DATA_ROOT = ROOT/'data/hotpotqa-distractor-public-20261024/validation'
SALT = 'concord-query-refresh-closed-20261024-v1'
N = 4
FAILED = ROOT/'runs/concord-query-refresh-fresh-v2-20261024'


def prepare(output):
    config = load_config(); config.require_model()
    commit, official = base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    from datasets import load_from_disk
    dataset = load_from_disk(str(DATA_ROOT))
    assert len(dataset) == 7405
    excluded = {r['benchmark_id'] for r in base.read(BENCH/'pioneer_augmented.json')['hotpotqa']}
    excluded.update(base.read(FAILED/'selection.json')['selected_ids'])
    ids = list(dataset['id'])
    selected = sorted((i for i in ids if i not in excluded),
        key=lambda i: hashlib.sha256((SALT+i).encode()).hexdigest())[:N]
    if len(selected) != N:
        raise ValueError('Insufficient unused questions')
    save(output/'selection.json', {'salt': SALT, 'count': N, 'population': len(ids),
        'excluded_ids': sorted(excluded), 'selected_ids': selected, 'selection_uses_only_id': True})
    prepared = {}
    coverage = []
    for number, benchmark_id in enumerate(selected, 1):
        row = dataset[ids.index(benchmark_id)]
        task = f'closed-{number:02d}'
        record = {'id': task, 'benchmark_id': benchmark_id, 'question': row['question'],
                  'answer': row['answer'], 'type': row['type'], 'level': row['level']}
        adapter = HotpotAdapter.from_pioneer_record(record, DATA_ROOT, output/'preparation',
            opaque_doc_ids=True, max_grep_per_event=None, max_tool_calls_per_event=1)
        fixture = output/'fixtures'/task
        shutil.copytree(adapter.instance_root, fixture/'pristine')
        bundle = base.load_hotpot_instance(adapter.instance_root)
        patches = patches_for(bundle.instance_root)
        race = BoundaryRestore(patches)
        receipts = [asdict(r) for r in race.apply_a_side_mutations(bundle.runtime)]
        if any(r['status'] != 'mutated' for r in receipts):
            raise ValueError('Uniform mutation failed')
        shutil.copytree(bundle.instance_root, fixture/'mutated')
        prepared[task] = {'benchmark_id': benchmark_id, 'patches': [asdict(p) for p in patches],
            'pristine_hashes': base.tree_hashes(fixture/'pristine'),
            'mutated_hashes': base.tree_hashes(fixture/'mutated')}
        # Post-selection dataset-contract audit only; never fed into a policy,
        # source ordering or question selection. Failure stops, never substitutes.
        missing = set(row['supporting_facts']['title'])-set(row['context']['title'])
        coverage.append({'task': task, 'missing_support_document_count': len(missing)})
        if missing:
            raise ValueError('Selected distractor record violates closed-corpus contract')
    save(output/'dataset-contract-audit.json', coverage)
    orders = list(itertools.permutations(MODES)); trials = []
    for repeat in (1, 2):
        for i, task in enumerate(sorted(prepared, reverse=repeat == 2)):
            for j, condition in enumerate(('stable', 'restore') if repeat == 1 else ('restore', 'stable')):
                for mode in orders[(i+j+3*(repeat-1)) % 6]:
                    trials.append({'task': task, 'condition': condition, 'repeat': repeat, 'mode': mode,
                        'id': f'{task}--{condition}--r{repeat}--{mode}'})
    sources = sorted((ROOT/'experiments').rglob('*.py')) + [ROOT/'agentip/config.py', ROOT/'agentip/model.py']
    # Retain algorithm and accounting declarations verbatim, replacing only this
    # independent experiment's sample, budget, fixtures and source manifest.
    protocol = base.read(FAILED/'protocol.json')
    protocol.update({'schema': 'concord-query-refresh-closed-v1', 'budget_guard': 650000,
        'max_requests': 500, 'trials': trials, 'prepared_tasks': prepared,
        'source_hashes': {str(p.relative_to(ROOT)): base.sha(p) for p in sources},
        'fixture_hashes': base.tree_hashes(output/'fixtures'),
        'config_sha256': base.sha(ROOT/'config.local.toml'), 'upstream_commit': commit,
        'adapted_upstream_hashes': official, 'model': config.model, 'base_url': config.base_url,
        'data_provenance': base.read(DATA_ROOT.parent/'provenance.json'),
        'sample': 'Four ID-only SHA256-ranked fresh questions from official distractor validation excluding44 seen IDs. All arms receive the same standard10 paragraphs without supporting-fact labels. Two repeats x stable/restore x3 arms=48 trials.',
        'new_workload': 'Official HotpotQA distractor natural questions/standard closed corpus with uniform first-sentence synchronization scenario; not original ConcordBench or fullwiki evaluation.',
        'reason_for_new_protocol': 'Prior fullwiki-top10 batch stopped at19th trial because max_events; both supporting documents absent. Correct closed-corpus data contract in independent batch; preserve all prior cost/failures, do not rerun its questions.',
        'algorithm_unchanged_from_failed_batch': {name: value for name, value in base.read(FAILED/'protocol.json')['source_hashes'].items() if name.startswith('experiments/concord_query_refresh/')},
        'coverage_audit': 'After ID selection verify standard corpus has its annotated support documents. Used only to detect dataset contract errors; no selection, ranking, prompt, mutation or runtime dependence. Any failure stops, no replacement.'})
    save(output/'protocol.json', protocol)
    for name in protocol['source_hashes']:
        target = output/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle: handle.write((ROOT/name).read_bytes())
    prior.check(output, protocol)
    for name, expected in protocol['algorithm_unchanged_from_failed_batch'].items():
        assert base.sha(ROOT/name) == expected
    print(json.dumps({'status': 'prepared', 'tasks': N, 'trials': len(trials),
        'excluded': len(excluded), 'budget_guard': protocol['budget_guard'], 'selected_ids': selected}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=('prepare', 'live', 'audit'))
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    {'prepare': prepare, 'live': pilot.live, 'audit': pilot.audit}[a.command](a.output.resolve())
