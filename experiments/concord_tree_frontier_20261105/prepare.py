"""Freeze legacy regressions and every new task family before model calls."""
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
from .fixtures import build_cases
from .projection import MODES, BASELINES, project


BUDGETS = (1200, 2400, 4800)
ANCHORS = ('identity-library_rules-paired-descriptive-s00-b2400',
           'identity-library_rules-paired-exact-s00-b2400',
           'identity-queue_config-shared-alias-s00-b2400')


def aggregate_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[json.dumps([row['cohort'], row['factors'], row['budget']], sort_keys=True)].append(row)
    groups = []
    for key, values in sorted(grouped.items()):
        cohort, factors, budget = json.loads(key); arms = {}
        for mode in MODES:
            selected = [r for r in values if r['mode'] == mode]
            arms[mode] = {'n': len(selected), 'all_required': sum(r['all_required'] for r in selected),
                'facts_complete': sum(r['fact_coverage'] for r in selected),
                'decisions_complete': sum(r['decision_coverage'] for r in selected),
                'identity_complete': sum(r['identity_coverage'] for r in selected),
                'mean_prompt_bytes': sum(r['prompt_bytes'] for r in selected)/len(selected)}
        groups.append({'cohort': cohort, 'factors': factors, 'budget': budget, 'arms': arms})
    return groups


def run(output):
    predecessor = ROOT/'runs/concord-tree-identity-20261105-v1'
    prior = json.loads((predecessor/'protocol.json').read_text())
    for name, digest in prior['source_hashes'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Frozen predecessor source changed: '+name)
    official = verify_official()
    old = json.loads((predecessor/'fixtures.json').read_text())
    old_prepared = {c['id']: c for c in json.loads((predecessor/'prepared.json').read_text())}
    new = []
    for base in build_cases():
        for budget in BUDGETS:
            case = copy.deepcopy(base); case['id'] += '-b'+str(budget); case['budget'] = budget
            new.append(case)
    cases = old+new
    new_ids = {c['id'] for c in new}
    live_new = [c['id'] for c in new if c['budget'] == 2400]
    live_ids = list(ANCHORS)+live_new
    if len(old) != 324 or len(new) != 72 or len(live_new) != 24 or len(set(live_ids)) != 27:
        raise ValueError('Unexpected fixed task schedule')
    hashes = dict(prior['source_hashes'])
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in Path(__file__).parent.glob('*.py')})
    output.mkdir(parents=True, exist_ok=False)
    save(output/'fixtures.json', cases)
    save(output/'screen-protocol.json', {
        'scope': 'Partial-expansion development experiment plus all frozen new task families; synthetic controlled continuations.',
        'cases': len(cases), 'modes': MODES, 'official': official, 'source_hashes': hashes,
        'fixtures_sha256': sha(output/'fixtures.json'), 'budgets': BUDGETS,
        'predecessor': str(predecessor.relative_to(ROOT)), 'old_fixtures_sha256': sha(predecessor/'fixtures.json'),
        'old_regression_cases': len(old), 'new_base_cases': 24, 'new_budget_cases': len(new),
        'live_case_ids': live_ids, 'live_new_case_ids': live_new, 'live_regression_anchors': ANCHORS,
        'live_repeats': 1, 'live_budget': 2400,
        'selection': 'All 24 new domain/task-type/seed cases run live, plus three named prior regression anchors. No coverage gate, no outcome filtering.',
        'hypothesis': 'Cross-source marginal leaf selection can reduce whole-source overexpansion; parent relevance may help or hurt relative to equal-information flat coverage.',
        'policy': 'Fixed 1/(1+n) global query-term discount and fixed tree factor 1+normalized parent top3 BM25 mean. No parameter search or per-domain rules.',
        'representation': 'New leaf methods remove Title/Aliases lines for scoring only, and remove query token positions occupied by matched public identities. Sent evidence and byte costs remain original.',
        'primary': 'Required fact and decision blocks plus needed identity mapping. Identity directory cannot substitute for scope/condition evidence.',
        'budget': 'All nonstock arms charge identical identity-directory increment against the same UTF8 body budget; every live token counts.',
        'data_design': 'Full public corpora precede target selection. 4/8/12 blocks per source assigned independently. No target-specific wording.',
        'no_outcome_tuning': True, 'source_updates_tested': False,
        'limitations': 'Synthetic text; two numerical/name/order seeds reuse templates; new families and old development anchors reported separately.',
    })
    rows, prepared = [], []
    for case in cases:
        cohort = 'new_tasks' if case['id'] in new_ids else 'regression'
        stock, parts, positions, sources = construct(case, output/'workspaces'/case['id'])
        stock[0]['content'] = stock[0]['content'].replace(
            'belong to the same plan document, even when the plan name appears only in its overview.',
            'belong to the same source document, even when its identity and aliases appear only in its header.')
        immutable = canonical([stock, parts]); navigation = source_navigation(stock, parts)
        ev = case['evaluator']; blocks = {b['id']: b for b in case['blocks']}
        facts, decisions, identities = set(ev['fact_ids']), set(ev['decision_ids']), set(ev['identity_sources'])
        modes = {}
        for mode in MODES:
            sent, stats = project(stock, parts, mode, case['budget'])
            if canonical([stock, parts]) != immutable:
                raise AssertionError('Selector mutated current observations')
            if cohort == 'regression' and mode in BASELINES:
                previous = old_prepared[case['id']]['modes'][mode]
                if sent != previous['messages'] or sources != previous['sources']:
                    raise AssertionError('Legacy baseline inputs changed')
            kept = {positions[tuple(p)] for p in stats['kept_positions']}
            identity_kept = {blocks[b]['source'] for b in kept if b.endswith('-header')}
            if mode != 'stock':
                identity_kept.update(navigation['titles'])
            f_ok, d_ok, i_ok = facts <= kept, decisions <= kept, identities <= identity_kept
            rows.append({'case': case['id'], 'cohort': cohort, 'mode': mode, 'factors': case['factors'], 'budget': case['budget'],
                'all_required': f_ok and d_ok and i_ok, 'fact_coverage': f_ok,
                'decision_coverage': d_ok, 'identity_coverage': i_ok,
                'raw_required_coverage': set(ev['required_ids']) <= kept, 'kept_ids': sorted(kept),
                'missing_ids': sorted(facts-kept), 'missing_decision_ids': sorted(decisions-kept),
                'missing_identity_sources': sorted(identities-identity_kept),
                'prompt_bytes': len(canonical(sent)), 'body_bytes': stats['old_kept_bytes'],
                'navigation_bytes': stats['navigation_bytes'], 'body_budget': stats['body_budget'],
                'charged_bytes': stats['charged_bytes'], 'active': stats['active']})
            modes[mode] = {'messages': sent, 'sources': sources, 'statistics': stats}
        prepared.append({'id': case['id'], 'cohort': cohort, 'seed': case['seed'],
            'question': case['question'], 'expected_answer': ev['answer'], 'factors': case['factors'],
            'budget': case['budget'], 'modes': modes, 'navigation': navigation, 'observation_parts': parts,
            'block_position_ids': [{'position': list(p), 'id': block_id} for p, block_id in sorted(positions.items())]})
    save(output/'prepared.json', prepared); save(output/'rows.json', rows)
    save(output/'screen-summary.json', {'cases': len(cases), 'rows': len(rows), 'groups': aggregate_rows(rows),
        'new_provider_tokens': 0, 'live_case_ids': live_ids, 'legacy_baseline_exact_inputs': len(old)})
    rng = random.Random(2026110547); schedule = list(live_ids); rng.shuffle(schedule)
    trials = []
    for case_id in schedule:
        order = list(MODES); rng.shuffle(order)
        trials.extend({'id': f'{case_id}--r1--{mode}', 'case': case_id, 'mode': mode} for mode in order)
    validate_prepared(prepared, trials)
    config = load_config(); config.require_model()
    if config.model != prior['model'] or config.base_url != prior['base_url']:
        raise ValueError('Model or endpoint changed from preceding batch')
    protocol = {
        'scope': '162 continuations: all 24 new tasks and 3 old regression anchors, six fixed arms, one repeat, budget 2400.',
        'model': config.model, 'base_url': config.base_url, 'tool_choice': TOOL_CHOICE,
        'max_response_tokens': 1200, 'max_requests_per_trial': 40, 'continuation_max_calls': 4,
        'request_limits_note': 'Shared transport ceiling remains 40; unchanged continuation loop limits each trial to four responses including answer.',
        'budget_guard': 2000000, 'max_requests': 4*len(trials),
        'network_error_policy': 'Stop whole batch on any infrastructure, protocol or tool error; no retry, no text-answer extraction.',
        'official': official, 'source_hashes': hashes, 'trials': trials,
        'prepared_sha256': sha(output/'prepared.json'), 'screen_protocol_sha256': sha(output/'screen-protocol.json'),
        'rows_sha256': sha(output/'rows.json'), 'screen_summary_sha256': sha(output/'screen-summary.json'),
        'quality_metric': 'Exact answer equality; cap failures and all billed cost retained.',
        'token_metric': 'All input/output including cached input, complete-source rereads and incomplete trials.',
        'accepted_finish_reasons': ['stop', 'tool_calls'], 'predecessor': str(predecessor.relative_to(ROOT)),
        'stability_scope': 'Within-family consistency across three domains and two seeds; single live repeat, reused templates, not statistical natural-task generalization.',
        'primary_contrasts': ['tree_frontier_nav vs flat_coverage_nav', 'tree_frontier_nav vs identity_flat_nav',
                              'tree_frontier_nav vs identity_complete_nav', 'tree_frontier_nav vs tree_nav', 'tree_frontier_nav vs stock'],
        'task_family_criteria': 'All six scheduled domain/seed instances strictly correct; report every paired cost direction, quality and same-input equality. No family removed after outcomes.',
        'operational_family_support': {
            'practical_advantage': 'Across all six new instances of a task family: all arms in the comparison correct, candidate lower full tokens on every pair, and pooled saving at least 10% versus both stock and identity_complete_nav.',
            'parent_specific_advantage': 'Report separately against identity_flat_nav and flat_coverage_nav. At least 5% pooled saving, lower cost on at least five of six pairs with no accuracy loss; never attribute differences of identical inputs to parent scoring.',
            'interpretation': 'Predeclared descriptive screening criteria, not statistical significance or natural-task generalization.',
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
    print(json.dumps({'status': 'prepared', 'cases': len(cases), 'rows': len(rows),
        'live_new_tasks': len(live_new), 'live_regressions': len(ANCHORS), 'trials': len(trials),
        'budget_guard': protocol['budget_guard'], 'prepared_bytes': (output/'prepared.json').stat().st_size}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
