"""Prepare the fixed 42-trial follow-up; never call a model or alter primary files.

Families were chosen after the offline mechanism screen, during the primary
live batch. The fourteen seeds were seen offline and reuse the same templates.
The all-or-none primary gate must pass before any output directory is created.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_demand.projection import project
from experiments.concord_tree_synthetic_20261105.screen import (
    ROOT, construct, completion_project, save, sha, verify_official,
)
from experiments.concord_tree_named_v3_20261105.transport import TOOL_CHOICE
from experiments.concord_tree_named_v3_20261105.live import validate_prepared
from experiments.concord_tree_navigation_20261105.prepare import MODES
from experiments.concord_tree_navigation_20261105.projection import (
    project_navigation, source_navigation,
)
from experiments.concord_tree_navigation_20261105.audit import (
    verify_hashes, verify_navigation, verify_rows,
)


PRIMARY = ROOT/'runs/concord-tree-navigation-20261105-v1'
FAMILIES = ('branch_consensus', 'cross_source')
SEEDS = tuple(range(1, 8))
LIVE_MODES = ('stock', 'tree_nav', 'flat_complete_nav')


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gate(protocol, summary, audit, usage, anchor_ids):
    """Reject the whole follow-up if either preselected family fails."""
    require(summary['status'] == 'completed', 'Primary is not completed')
    require(audit['status'] == 'passed_completed_run' and audit['experiment_completed'],
            'Primary independent audit did not pass a complete run')
    require(len(protocol['trials']) == len(summary['trials']) == audit['planned_trials']
            == audit['trials_with_metrics'] == 84, 'Primary trial count differs from 84')
    require(not audit['partial_trials'] and audit['transport_errors'] == 0
            and audit['provider_accounting_complete'] and not usage['failed']
            and usage['accounting_complete'], 'Primary has incomplete execution/accounting')
    require(summary['usage'] == usage, 'Primary summary/usage mismatch')
    require(audit['ledger_totals']['total_tokens'] == usage['reported_total_tokens']
            and audit['ledger_totals']['requests'] == usage['attempted_requests'],
            'Primary audit/usage mismatch')
    planned = {t['id']: t for t in protocol['trials']}
    rows = {r['id']: r for r in summary['trials']}
    require(len(rows) == len(planned) == 84 and set(rows) == set(planned),
            'Primary summary schedule mismatch')
    checks = []
    for case_id in anchor_ids:
        for repeat in (1, 2):
            arms = {}
            for mode in LIVE_MODES:
                trial_id = f'{case_id}--r{repeat}--{mode}'
                row = rows[trial_id]
                require(row['case'] == case_id and row['mode'] == mode
                        and row['correct'] is True and row['incomplete'] is False,
                        'Follow-up gate failed quality: '+trial_id)
                arms[mode] = row['total_tokens']
            require(arms['tree_nav'] < arms['flat_complete_nav'],
                    f'Follow-up gate failed strict token advantage: {case_id} r{repeat}')
            checks.append({'case': case_id, 'repeat': repeat, 'tokens': arms,
                           'all_three_correct': True, 'tree_below_completion': True})
    require(len(checks) == 4, 'Expected exactly two family anchors and two repeats')
    return checks


def run(output, primary=PRIMARY):
    output, primary = Path(output).resolve(), Path(primary).resolve()
    plan = read(primary/'followup-plan.json')
    protocol = read(primary/'protocol.json')
    require(sha(primary/'protocol.json') == plan['primary_protocol_sha256'],
            'Primary protocol changed since follow-up plan')
    require(sha(primary/'fixtures.json') == plan['primary_fixtures_sha256'],
            'Primary fixtures changed since follow-up plan')
    require(plan['families'] == list(FAMILIES) and plan['seeds'] == list(SEEDS)
            and plan['prepared_modes'] == list(MODES)
            and plan['live_modes'] == list(LIVE_MODES) and plan['live_repeats'] == [1]
            and plan['planned_trials'] == 42 and plan['budget_guard'] == 350000
            and plan['max_requests'] == 168
            and plan['body_and_navigation_budget_bytes'] == 2400
            and plan['continuation_max_calls'] == 4, 'Follow-up plan differs from fixed scope')
    require(not (primary/'failure.json').exists(), 'Primary failure record exists')
    fixtures = read(primary/'fixtures.json')
    cases = [c for c in fixtures if c.get('factors', {}).get('family') in FAMILIES
             and c.get('seed') in SEEDS]
    anchors = [c for c in fixtures if c.get('factors', {}).get('family') in FAMILIES
               and c.get('seed') == 0]
    require(len(cases) == 14 and {(c['factors']['family'], c['seed']) for c in cases}
            == {(f, s) for f in FAMILIES for s in SEEDS}, 'Missing or duplicated fixed seeds')
    require(len(anchors) == 2 and {c['factors']['family'] for c in anchors} == set(FAMILIES),
            'Missing or duplicated family anchors')
    live_ids = [c['id'] for c in cases]
    anchor_ids = [c['id'] for c in anchors]
    require(live_ids == plan['case_ids'] and anchor_ids == plan['primary_anchor_case_ids'],
            'Selected case IDs differ from recorded plan')
    require(all(c['budget'] == 2400 for c in cases + anchors), 'Unexpected body budget')
    gate_checks = gate(protocol, read(primary/'summary.json'), read(primary/'audit.json'),
                       read(primary/'usage.json'), anchor_ids)
    verify_hashes(primary, protocol)
    official = verify_official()
    require(official == protocol['official'], 'Official source declaration changed')
    config = load_config(); config.require_model()
    require(config.model == protocol['model'] and config.base_url == protocol['base_url'],
            'Follow-up model or endpoint differs from primary')
    require(protocol['tool_choice'] == TOOL_CHOICE
            and protocol['max_response_tokens'] == 1200
            and protocol['max_requests_per_trial'] == 40
            and protocol['continuation_max_calls'] == 4
            and protocol['accepted_finish_reasons'] == ['stop', 'tool_calls'],
            'Unexpected primary provider protocol')
    hashes = dict(protocol['source_hashes'])
    for source in sorted(Path(__file__).parent.glob('*.py')):
        name = str(source.relative_to(ROOT))
        require(name not in hashes, 'Confirmation package already occurs in primary freeze')
        hashes[name] = sha(source)
    require(len(hashes) == len(protocol['source_hashes'])+2,
            'Confirmation package must contain exactly its two planned Python files')
    rows = [r for r in read(primary/'rows.json') if r['case'] in live_ids]
    by_row = {(r['case'], r['mode']): r for r in rows}
    require(len(rows) == len(by_row) == 98 and set(by_row)
            == {(c, m) for c in live_ids for m in MODES}, 'Incomplete primary offline rows')
    origin_hashes = {name: sha(primary/name) for name in (
        'protocol.json', 'fixtures.json', 'followup-plan.json', 'summary.json',
        'audit.json', 'usage.json', 'rows.json')}

    output.mkdir(parents=True, exist_ok=False)
    save(output/'fixtures.json', cases)
    save(output/'followup-plan.json', plan)
    save(output/'screen-protocol.json', {
        'scope': 'Fourteen previously screened seeds of two selected templates; same-template live follow-up only.',
        'cases': 14, 'modes': MODES, 'official': official, 'source_hashes': hashes,
        'fixtures_sha256': sha(output/'fixtures.json'), 'live_case_ids': live_ids,
        'live_modes': LIVE_MODES, 'live_repeats': 1,
        'selection': plan['selection_reason'], 'selection_timing': plan['selection_timing'],
        'data_exposure': plan['data_exposure'], 'primary': str(primary.relative_to(ROOT)),
        'primary_evidence_sha256': origin_hashes, 'execution_gate_passed': gate_checks,
        'budget': 'Same 2400 bytes: navigation UTF8 increment deducted from body allowance; all live tokens count.',
        'no_new_templates': True, 'model_calls_by_preparation': 0,
    })
    prepared = []
    for case in cases:
        stock, parts, positions, sources = construct(case, output/'workspaces'/case['id'])
        stock[0]['content'] = stock[0]['content'].replace(
            'belong to the same plan document, even when the plan name appears only in its overview.',
            'belong to the same source document, even when its identity appears only in its header.')
        immutable = canonical([stock, parts])
        navigation = source_navigation(stock, parts)
        modes = {}
        for mode in MODES:
            if mode.endswith('_nav'):
                sent, stats = project_navigation(stock, parts, mode[:-4], case['budget'])
            elif mode == 'flat_complete':
                sent, stats = completion_project(stock, parts, case['budget'])
            else:
                sent, stats = project(stock, parts, mode, case['budget'])
            require(immutable == canonical([stock, parts]), 'Selector mutated common observations')
            row = by_row[case['id'], mode]
            kept = sorted(positions[tuple(p)] for p in stats['kept_positions'])
            require(kept == row['kept_ids'] and stats['old_kept_bytes'] == row['body_bytes']
                    and len(canonical(sent)) == row['prompt_bytes']
                    and stats['active'] == row['active'], 'Projection differs from primary offline row')
            modes[mode] = {'messages': sent, 'sources': sources}
        prepared.append({'id': case['id'], 'question': case['question'],
            'expected_answer': case['evaluator']['answer'], 'factors': case['factors'],
            'budget': case['budget'], 'modes': modes, 'navigation': navigation,
            'observation_parts': parts,
            'block_position_ids': [{'position': list(p), 'id': block_id}
                                   for p, block_id in sorted(positions.items())]})
    save(output/'rows.json', rows)
    save(output/'prepared.json', prepared)
    groups = defaultdict(list)
    for row in rows:
        groups[json.dumps([row['factors'], row['budget']], sort_keys=True)].append(row)
    aggregate = []
    for key, values in sorted(groups.items()):
        factors, budget = json.loads(key); arms = {}
        for mode in MODES:
            rr = [r for r in values if r['mode'] == mode]
            arms[mode] = {'n': len(rr), 'all_required': sum(r['all_required'] for r in rr),
                'facts_complete': sum(r['fact_coverage'] for r in rr),
                'identity_complete': sum(r['identity_coverage'] for r in rr),
                'mean_prompt_bytes': sum(r['prompt_bytes'] for r in rr)/len(rr)}
        aggregate.append({'factors': factors, 'budget': budget, 'arms': arms})
    save(output/'screen-summary.json', {'cases': 14, 'rows': 98, 'groups': aggregate,
        'new_provider_tokens': 0, 'live_case_ids': live_ids,
        'primary_offline_rows_reused_exactly': True})
    trials = []; rng = random.Random(2026110520)
    for case_id in live_ids:
        order = list(LIVE_MODES); rng.shuffle(order)
        trials.extend({'id': f'{case_id}--r1--{mode}', 'case': case_id, 'mode': mode}
                      for mode in order)
    validate_prepared(prepared, trials)
    case_map = {c['id']: c for c in read(output/'prepared.json')}
    verify_navigation(output, case_map)
    verify_rows(output, case_map)
    followup_protocol = {key: protocol[key] for key in (
        'model', 'base_url', 'tool_choice', 'max_response_tokens', 'max_requests_per_trial',
        'continuation_max_calls', 'request_limits_note', 'network_error_policy',
        'quality_metric', 'token_metric', 'accepted_finish_reasons')}
    followup_protocol.update({
        'scope': '42 conditional same-template continuations: 2 offline-selected families, seeds 1..7, 3 arms, one repeat.',
        'budget_guard': 350000, 'max_requests': 168, 'official': official,
        'source_hashes': hashes, 'trials': trials,
        'prepared_sha256': sha(output/'prepared.json'),
        'screen_protocol_sha256': sha(output/'screen-protocol.json'),
        'rows_sha256': sha(output/'rows.json'),
        'screen_summary_sha256': sha(output/'screen-summary.json'),
        'followup_plan_sha256': sha(output/'followup-plan.json'),
        'predecessor': str(primary.relative_to(ROOT)), 'primary_evidence_sha256': origin_hashes,
        'execution_gate_passed': gate_checks, 'live_case_ids': live_ids,
        'stability_scope': 'One repeat per seed. The reused audit two-repeat consistent_conditions lists are empty by construction; no repeat-stability or new-template generalization claim.',
        'selection_scope': plan['scope'], 'data_exposure': plan['data_exposure'],
    })
    save(output/'protocol.json', followup_protocol)
    for name, digest in hashes.items():
        require(sha(ROOT/name) == digest, 'Source changed while preparing: '+name)
        target = output/'code_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT/name).read_bytes())
    require(all(sha(primary/name) == digest for name, digest in origin_hashes.items()),
            'Primary evidence changed during preparation')
    print(json.dumps({'status': 'prepared', 'cases': 14, 'offline_rows': 98,
        'trials': len(trials), 'live_modes': LIVE_MODES, 'budget_guard': 350000,
        'max_requests': 168, 'gate': 'passed_both_families', 'model_calls': 0}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--primary', default=PRIMARY, type=Path)
    args = parser.parse_args()
    run(args.output, args.primary)
