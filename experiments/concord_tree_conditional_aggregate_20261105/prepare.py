"""Freeze a new combined task family; do not tune the existing selector."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_synthetic_20261105.screen import ROOT, construct, save, sha, verify_official
from experiments.concord_tree_named_v3_20261105.transport import TOOL_CHOICE
from experiments.concord_tree_named_v3_20261105.live import validate_prepared
from experiments.concord_tree_identity_20261105.projection import source_navigation
from experiments.concord_tree_frontier_20261105.projection import project
from .fixtures import build_cases


MODES = ('stock', 'identity_complete_nav', 'flat_coverage_nav', 'tree_frontier_nav')
BUDGETS = (1200, 2400, 4800)
REPEATS = (1, 2)


def run(output):
    predecessor = ROOT/'runs/concord-tree-frontier-20261105-v1'
    prior = json.loads((predecessor/'protocol.json').read_text())
    for name, digest in prior['source_hashes'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Frozen predecessor source changed: '+name)
    official = verify_official()
    base_cases = build_cases()
    if len(base_cases) != 12 or len({c['id'] for c in base_cases}) != 12:
        raise ValueError('Expected the complete twelve-case design')
    cases = []
    for base in base_cases:
        for budget in BUDGETS:
            case = copy.deepcopy(base)
            case['id'] += '-b'+str(budget)
            case['budget'] = budget
            cases.append(case)
    live_ids = [c['id'] for c in cases if c['budget'] == 2400]
    hashes = dict(prior['source_hashes'])
    package = Path(__file__).parent
    if not (package/'audit.py').is_file():
        raise ValueError('Independent audit must exist before freezing')
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in package.glob('*.py')})
    output.mkdir(parents=True, exist_ok=False)
    save(output/'fixtures.json', cases)
    save(output/'screen-protocol.json', {
        'scope': 'Combined within-source condition evaluation and cross-source aggregation, synthetic controlled continuations.',
        'cases': len(cases), 'modes': MODES, 'official': official, 'source_hashes': hashes,
        'fixtures_sha256': sha(output/'fixtures.json'), 'budgets': BUDGETS,
        'predecessor': str(predecessor.relative_to(ROOT)), 'new_base_cases': 12,
        'live_case_ids': live_ids, 'live_repeats': len(REPEATS), 'live_budget': 2400,
        'selection': 'All twelve domain/reference/seed combinations, both repetitions, no selection by coverage or model outcomes.',
        'hypothesis': 'A single fixed source-aware partial selector may combine within-source condition/fact association and sparse cross-source coverage.',
        'policy': 'Exact frozen frontier project function and all parameters from previous experiment; no algorithm, scoring, shared protocol-prompt or tuning change.',
        'representation': 'Same original observation text, provenance and shared identity directory as before; only source content and query tasks are new.',
        'primary': 'Three fact blocks and three corresponding threshold/applicability blocks; named questions also need public identity mapping.',
        'budget': 'All pruned arms charge the identical public identity directory against a common UTF8 evidence allowance; actual full model tokens reported separately.',
        'data_design': 'Complete public documents generated before target selection; source sizes 4/8/12 assigned independently; named/descriptive pair share corpus, targets, loads and gold.',
        'no_outcome_tuning': True, 'source_updates_tested': False,
        'limitations': 'Synthetic task templates; two seeds and two live repeats, not real deployment or original ConcordBench.',
    })
    rows, prepared = [], []
    for case in cases:
        stock, parts, positions, sources = construct(case, output/'workspaces'/case['id'])
        stock[0]['content'] = stock[0]['content'].replace(
            'belong to the same plan document, even when the plan name appears only in its overview.',
            'belong to the same source document, even when its identity and aliases appear only in its header.')
        immutable = canonical([stock, parts])
        navigation = source_navigation(stock, parts)
        ev = case['evaluator']; blocks = {b['id']: b for b in case['blocks']}
        facts, decisions, identities = set(ev['fact_ids']), set(ev['decision_ids']), set(ev['identity_sources'])
        modes = {}
        for mode in MODES:
            sent, stats = project(stock, parts, mode, case['budget'])
            if canonical([stock, parts]) != immutable:
                raise AssertionError('Selector mutated current observations')
            kept = {positions[tuple(p)] for p in stats['kept_positions']}
            identity_kept = {blocks[b]['source'] for b in kept if b.endswith('-header')}
            if mode != 'stock':
                identity_kept.update(navigation['titles'])
            f_ok, d_ok, i_ok = facts <= kept, decisions <= kept, identities <= identity_kept
            rows.append({'case': case['id'], 'cohort': 'new_tasks', 'mode': mode, 'factors': case['factors'], 'budget': case['budget'],
                'all_required': f_ok and d_ok and i_ok, 'fact_coverage': f_ok,
                'decision_coverage': d_ok, 'identity_coverage': i_ok,
                'raw_required_coverage': set(ev['required_ids']) <= kept, 'kept_ids': sorted(kept),
                'missing_ids': sorted(facts-kept), 'missing_decision_ids': sorted(decisions-kept),
                'missing_identity_sources': sorted(identities-identity_kept),
                'prompt_bytes': len(canonical(sent)), 'body_bytes': stats['old_kept_bytes'],
                'navigation_bytes': stats['navigation_bytes'], 'body_budget': stats['body_budget'],
                'charged_bytes': stats['charged_bytes'], 'active': stats['active']})
            modes[mode] = {'messages': sent, 'sources': sources, 'statistics': stats}
        prepared.append({'id': case['id'], 'cohort': 'new_tasks', 'seed': case['seed'],
            'question': case['question'], 'expected_answer': ev['answer'], 'factors': case['factors'],
            'budget': case['budget'], 'modes': modes, 'navigation': navigation, 'observation_parts': parts,
            'block_position_ids': [{'position': list(p), 'id': block_id} for p, block_id in sorted(positions.items())]})
    save(output/'prepared.json', prepared); save(output/'rows.json', rows)
    # The inherited aggregate assumes six arms; aggregate explicitly over the
    # selected four without manufacturing empty arms or divisions by zero.
    grouped = defaultdict(list)
    for row in rows:
        grouped[json.dumps([row['factors'], row['budget']], sort_keys=True)].append(row)
    groups = []
    for key, values in sorted(grouped.items()):
        factors, budget = json.loads(key)
        arms = {}
        for mode in MODES:
            selected = [r for r in values if r['mode'] == mode]
            arms[mode] = {'n': len(selected), 'all_required': sum(r['all_required'] for r in selected),
                'facts_complete': sum(r['fact_coverage'] for r in selected),
                'decisions_complete': sum(r['decision_coverage'] for r in selected),
                'identity_complete': sum(r['identity_coverage'] for r in selected),
                'mean_prompt_bytes': sum(r['prompt_bytes'] for r in selected)/len(selected)}
        groups.append({'cohort': 'new_tasks', 'factors': factors, 'budget': budget, 'arms': arms})
    save(output/'screen-summary.json', {'cases': len(cases), 'rows': len(rows), 'groups': groups,
        'new_provider_tokens': 0, 'live_case_ids': live_ids})
    rng = random.Random(2026110563)
    trials = []
    for repeat in REPEATS:
        schedule = list(live_ids); rng.shuffle(schedule)
        for case_id in schedule:
            order = list(MODES); rng.shuffle(order)
            trials.extend({'id': f'{case_id}--r{repeat}--{mode}', 'case': case_id, 'mode': mode} for mode in order)
    validate_prepared(prepared, trials)
    config = load_config(); config.require_model()
    if config.model != prior['model'] or config.base_url != prior['base_url']:
        raise ValueError('Model or endpoint changed from the preceding batch')
    protocol = {
        'scope': '96 continuations: all twelve combined conditional aggregation tasks, four fixed arms, two repeats, evidence budget 2400.',
        'model': config.model, 'base_url': config.base_url, 'tool_choice': TOOL_CHOICE,
        'max_response_tokens': 1200, 'max_requests_per_trial': 40, 'continuation_max_calls': 4,
        'request_limits_note': 'Shared transport ceiling 40; unchanged continuation loop permits only four responses including answer.',
        'budget_guard': 2500000, 'max_requests': 4*len(trials),
        'network_error_policy': 'Stop whole batch on any infrastructure, protocol or tool error; no retry, no text-answer extraction.',
        'official': official, 'source_hashes': hashes, 'trials': trials,
        'prepared_sha256': sha(output/'prepared.json'), 'screen_protocol_sha256': sha(output/'screen-protocol.json'),
        'rows_sha256': sha(output/'rows.json'), 'screen_summary_sha256': sha(output/'screen-summary.json'),
        'quality_metric': 'Exact answer equality; cap failures and all billed cost retained.',
        'token_metric': 'All input/output including cached input, complete-source rereads and incomplete trials.',
        'accepted_finish_reasons': ['stop', 'tool_calls'], 'predecessor': str(predecessor.relative_to(ROOT)),
        'stability_scope': 'Two numerical/name/order seeds and two identical-input live repetitions; report each repeat and pooled pairs, not statistical natural-task generalization.',
        'primary_contrasts': ['tree_frontier_nav vs flat_coverage_nav', 'tree_frontier_nav vs identity_complete_nav', 'tree_frontier_nav vs stock'],
        'operational_family_support': {
            'families': ['named', 'descriptive'],
            'practical_advantage': 'For each reference family of six cases and two repeats: all twelve matched trials correct on both sides and candidate strictly cheaper on every paired trial, with pooled saving at least 10% versus both stock and identity_complete_nav.',
            'parent_specific_advantage': 'Only frontier versus flat_coverage isolates parent factor: candidate correct on all twelve trials, pooled saving at least 5%, at least five of six cases with different initial inputs cheaper on two-repeat total, and no paired trial where control is correct but candidate is wrong. Identical-input cases remain in the full cost table but cannot count toward the five causal-support cases.',
            'interpretation': 'Fixed descriptive screening criteria. Report same-input trajectory differences separately. Do not adjust thresholds after seeing results.',
        },
        'source_updates_tested': False,
    }
    save(output/'protocol.json', protocol)
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Source changed during preparation: '+name)
        target = output/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT/name).read_bytes())
    print(json.dumps({'status': 'prepared', 'cases': len(cases), 'rows': len(rows), 'trials': len(trials),
        'budget_guard': protocol['budget_guard']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
