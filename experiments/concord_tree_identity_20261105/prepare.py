"""Freeze a balanced title/alias/description comparison before provider calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_synthetic_20261105.screen import (
    ROOT, construct, save, sha, verify_official,
)
from experiments.concord_tree_named_v3_20261105.transport import TOOL_CHOICE
from experiments.concord_tree_named_v3_20261105.live import validate_prepared
from .fixtures import build_cases
from .projection import MODES, project, source_navigation


BUDGETS = (1200, 2400, 4800)


def aggregate_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[json.dumps([row['factors'], row['budget']], sort_keys=True)].append(row)
    result = []
    for key, values in sorted(groups.items()):
        factors, budget = json.loads(key)
        arms = {}
        for mode in MODES:
            selected = [r for r in values if r['mode'] == mode]
            arms[mode] = {'n': len(selected), 'all_required': sum(r['all_required'] for r in selected),
                'facts_complete': sum(r['fact_coverage'] for r in selected),
                'decisions_complete': sum(r['decision_coverage'] for r in selected),
                'identity_complete': sum(r['identity_coverage'] for r in selected),
                'mean_prompt_bytes': sum(r['prompt_bytes'] for r in selected)/len(selected)}
        result.append({'factors': factors, 'budget': budget, 'arms': arms})
    return result


def run(output):
    predecessor = ROOT/'runs/concord-tree-navigation-20261105-v1'
    prior = json.loads((predecessor/'protocol.json').read_text())
    for name, digest in prior['source_hashes'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Frozen predecessor code changed: '+name)
    official = verify_official()
    cases = []
    for base in build_cases():
        for budget in BUDGETS:
            case = copy.deepcopy(base)
            case['id'] += '-b'+str(budget)
            case['budget'] = budget
            cases.append(case)
    live_ids = [c['id'] for c in cases if c['seed'] == 0 and c['budget'] == 2400]
    if len(cases) != 324 or len(live_ids) != 27 or len({c['id'] for c in cases}) != 324:
        raise ValueError('Unexpected fixed factorial schedule')
    hashes = dict(prior['source_hashes'])
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in Path(__file__).parent.glob('*.py')})
    output.mkdir(parents=True, exist_ok=False)
    save(output/'fixtures.json', cases)
    save(output/'screen-protocol.json', {
        'scope': 'Balanced constructed cross-domain development test; no live source updates or model-generated seed history.',
        'cases': len(cases), 'modes': MODES, 'official': official, 'source_hashes': hashes,
        'fixtures_sha256': sha(output/'fixtures.json'), 'budgets': BUDGETS,
        'live_case_ids': live_ids, 'live_repeats': 1, 'live_budget': 2400,
        'selection': 'All 3 domains x 3 structures x 3 reference modes at seed zero and budget 2400, regardless of coverage or model outcome.',
        'corpus_generation': 'Public documents are generated before independently selecting query targets. All sources within a domain share a template; no target-specific wording.',
        'primary': 'Required fact and decision blocks plus necessary source identities retained. Navigation can supply identity, never applicability decisions.',
        'budget': 'Same UTF8 allowance includes incremental Title+Aliases directory bytes. Full history, catalogs, rereads and all model input/output count live.',
        'uniform_policy': 'No domain dictionaries, learned weights, answer labels or conditional domain switching. Each arm has one fixed ranking rule.',
        'no_identity_match': 'The same rank tuple remains active; identity_complete equals max-source completion and identity_tree equals mean-top3 tree when no metadata phrase matches.',
        'generalization_limit': 'Synthetic templates, explicit public aliases, one live seed per cell; this is not natural-task or universal superiority evidence.',
        'no_outcome_selection_or_tuning': True,
    })
    rows, prepared = [], []
    for case in cases:
        stock, parts, positions, sources = construct(case, output/'workspaces'/case['id'])
        stock[0]['content'] = stock[0]['content'].replace(
            'belong to the same plan document, even when the plan name appears only in its overview.',
            'belong to the same source document, even when its identity and aliases appear only in its header.')
        original = canonical([stock, parts]); navigation = source_navigation(stock, parts)
        ev = case['evaluator']; blocks = {b['id']: b for b in case['blocks']}
        facts, decisions, identities = set(ev['fact_ids']), set(ev['decision_ids']), set(ev['identity_sources'])
        modes = {}
        for mode in MODES:
            sent, stats = project(stock, parts, mode, case['budget'])
            if canonical([stock, parts]) != original:
                raise AssertionError('Selector mutated public observations')
            kept = {positions[tuple(p)] for p in stats['kept_positions']}
            identity_kept = {blocks[b]['source'] for b in kept if b.endswith('-header')}
            if mode != 'stock':
                identity_kept.update(navigation['titles'])
            fact_ok, decision_ok, identity_ok = facts <= kept, decisions <= kept, identities <= identity_kept
            rows.append({'case': case['id'], 'mode': mode, 'factors': case['factors'], 'budget': case['budget'],
                'all_required': fact_ok and decision_ok and identity_ok, 'fact_coverage': fact_ok,
                'decision_coverage': decision_ok, 'identity_coverage': identity_ok,
                'raw_required_coverage': set(ev['required_ids']) <= kept,
                'kept_ids': sorted(kept), 'missing_ids': sorted(facts-kept),
                'missing_decision_ids': sorted(decisions-kept), 'missing_identity_sources': sorted(identities-identity_kept),
                'prompt_bytes': len(canonical(sent)), 'body_bytes': stats['old_kept_bytes'],
                'navigation_bytes': stats['navigation_bytes'], 'body_budget': stats['body_budget'],
                'charged_bytes': stats['charged_bytes'], 'active': stats['active']})
            modes[mode] = {'messages': sent, 'sources': sources, 'statistics': stats}
        prepared.append({'id': case['id'], 'question': case['question'], 'expected_answer': ev['answer'],
            'seed': case['seed'], 'factors': case['factors'], 'budget': case['budget'],
            'modes': modes, 'navigation': navigation, 'observation_parts': parts,
            'block_position_ids': [{'position': list(p), 'id': block_id} for p, block_id in sorted(positions.items())]})
    save(output/'prepared.json', prepared); save(output/'rows.json', rows)
    groups = aggregate_rows(rows)
    save(output/'screen-summary.json', {'cases': len(cases), 'rows': len(rows), 'groups': groups,
        'new_provider_tokens': 0, 'live_case_ids': live_ids})
    rng = random.Random(2026110531)
    schedule = list(live_ids); rng.shuffle(schedule)
    trials = []
    for case_id in schedule:
        order = list(MODES); rng.shuffle(order)
        trials.extend({'id': f'{case_id}--r1--{mode}', 'case': case_id, 'mode': mode} for mode in order)
    validate_prepared(prepared, trials)
    config = load_config(); config.require_model()
    if config.model != prior['model'] or config.base_url != prior['base_url']:
        raise ValueError('Model or provider changed from preceding experiments')
    protocol = {
        'scope': '162 single-repeat synthetic continuations: 3 domains x 3 structures x 3 reference styles x 6 arms, seed zero, shared budget 2400.',
        'model': config.model, 'base_url': config.base_url, 'tool_choice': TOOL_CHOICE,
        'max_response_tokens': 1200, 'max_requests_per_trial': 40, 'continuation_max_calls': 4,
        'request_limits_note': 'Shared transport ceiling 40; unchanged continuation runner enforces 4 responses including answer.',
        'budget_guard': 1300000, 'max_requests': len(trials)*4,
        'network_error_policy': 'Stop entire batch on any infrastructure/protocol/tool error; no retry or text-answer extraction.',
        'official': official, 'source_hashes': hashes, 'trials': trials,
        'prepared_sha256': sha(output/'prepared.json'), 'screen_protocol_sha256': sha(output/'screen-protocol.json'),
        'rows_sha256': sha(output/'rows.json'), 'screen_summary_sha256': sha(output/'screen-summary.json'),
        'quality_metric': 'Exact answer match. Four-response cap failures retain all reported costs.',
        'token_metric': 'All provider input and output, including cached input and failed/capped requests.',
        'stability_scope': 'One live seed and repeat per factor cell. Cross-factor consistency and regressions are descriptive, not statistical generalization.',
        'accepted_finish_reasons': ['stop', 'tool_calls'], 'predecessor': str(predecessor.relative_to(ROOT)),
        'primary_contrasts': ['identity_tree_nav vs identity_complete_nav', 'identity_tree_nav vs tree_nav',
                              'identity_tree_nav vs stock', 'tree_nav vs title_complete_nav'],
        'generalization_criteria': 'Report accuracy and paired cost per domain/reference/structure; count regressions, equal inputs and incomplete trials. A cheap wrong/capped trial is never a success.',
        'source_updates_tested': False,
    }
    save(output/'protocol.json', protocol)
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Source changed during freeze: '+name)
        target = output/'code_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT/name).read_bytes())
    print(json.dumps({'status': 'prepared', 'cases': len(cases), 'rows': len(rows),
        'trials': len(trials), 'budget_guard': protocol['budget_guard'],
        'prepared_bytes': (output/'prepared.json').stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
