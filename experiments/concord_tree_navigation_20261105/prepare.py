"""Freeze and screen navigation ablations before any new provider calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from agentip.config import load_config
from experiments.concord_migration.transport import canonical
from experiments.concord_demand.projection import project
from experiments.concord_tree_synthetic_20261105.fixtures import build_cases as old_cases
from experiments.concord_tree_synthetic_20261105.screen import (
    ROOT, construct, completion_project, save, sha, verify_official,
)
from experiments.concord_tree_named_v3_20261105.transport import TOOL_CHOICE
from experiments.concord_tree_named_v3_20261105.live import validate_prepared
from .fixtures import build_cases as new_cases
from .projection import project_navigation, source_navigation


MODES = ('stock', 'flat', 'tree', 'flat_complete', 'flat_nav', 'tree_nav', 'flat_complete_nav')
OLD_LIVE = ('s00-same_source-strong-header_only-b2400',
            's00-cross_source-strong-every_block-b2400')


def evaluation(case):
    """Evaluation only; never passed to a selector or provider."""
    ev = case['evaluator']
    facts = set(ev.get('fact_ids', [x for x in ev['required_ids'] if not x.endswith('-header')]))
    by_id = {b['id']: b for b in case['blocks']}
    if 'identity_sources' in ev:
        identities = set(ev['identity_sources'])
    else:
        identities = {by_id[x]['source'] for x in ev['required_ids'] if x.endswith('-header')}
    return facts, identities


def run(output):
    official = verify_official()
    predecessor = ROOT/'runs/concord-tree-synthetic-20261105-v1'
    old_screen = json.loads((predecessor/'screen-protocol.json').read_text())
    for name, digest in old_screen['source_hashes'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Predecessor source changed: '+name)
    prior_prepared = {c['id']: c for c in json.loads((predecessor/'prepared.json').read_text())}
    old = old_cases(); new = new_cases()
    cases = old + new
    live_ids = list(OLD_LIVE) + [c['id'] for c in new if c['seed'] == 0]
    if len(live_ids) != 6 or len(set(c['id'] for c in cases)) != len(cases):
        raise ValueError('Unexpected fixed case schedule')
    hashes = dict(old_screen['source_hashes'])
    for package in (Path(__file__).parent, ROOT/'experiments/concord_tree_named_v3_20261105'):
        hashes.update({str(p.relative_to(ROOT)): sha(p) for p in package.glob('*.py')})
    output.mkdir(parents=True, exist_ok=False)
    save(output/'fixtures.json', cases)
    screen_protocol = {
        'scope': 'Development mechanism screen; no source mutations, no model-generated seed history.',
        'cases': len(cases), 'modes': MODES, 'official': official,
        'source_hashes': hashes, 'fixtures_sha256': sha(output/'fixtures.json'),
        'live_case_ids': live_ids, 'live_repeats': 2,
        'selection': 'Two named old regression anchors selected from prior results; all four new families seed zero, regardless of screen outcome.',
        'primary': 'Required factual blocks plus source identity retained; identity may be supplied by observed title directory in navigation arms.',
        'identity_rule': 'Non-navigation needs original required header; navigation may supply its exact identity, never its other body content.',
        'budget': 'Original body budget unchanged for baseline arms. Navigation incremental UTF8 inventory bytes deducted before selecting bodies. Old source catalogs and history remain; all live tokens count.',
        'no_live_gate': True, 'new_template_outcome_tuning': False,
        'comparisons': ['tree_nav vs tree isolates the complete navigation modification including budget tradeoff',
                        'tree_nav vs flat_nav and flat_complete_nav compares selection with identical navigation',
                        'tree_nav vs stock compares continuation cost against full Concord evidence'],
    }
    save(output/'screen-protocol.json', screen_protocol)
    rows, prepared = [], []
    for case in cases:
        stock, parts, positions, sources = construct(case, output/'workspaces'/case['id'])
        if case['id'] not in prior_prepared:
            stock[0]['content'] = stock[0]['content'].replace(
                'belong to the same plan document, even when the plan name appears only in its overview.',
                'belong to the same source document, even when its identity appears only in its header.')
        immutable = canonical([stock, parts])
        navigation = source_navigation(stock, parts)
        facts, identities = evaluation(case)
        by_id = {b['id']: b for b in case['blocks']}
        modes = {}
        for mode in MODES:
            if mode.endswith('_nav'):
                sent, stats = project_navigation(stock, parts, mode[:-4], case['budget'])
            elif mode == 'flat_complete':
                sent, stats = completion_project(stock, parts, case['budget'])
            else:
                sent, stats = project(stock, parts, mode, case['budget'])
            if immutable != canonical([stock, parts]):
                raise AssertionError('Selector mutated common observations')
            kept = {positions[tuple(p)] for p in stats['kept_positions']}
            identity_kept = {by_id[x]['source'] for x in kept if x.endswith('-header')}
            nav_bytes = 0
            if mode.endswith('_nav'):
                identity_kept.update(navigation['titles'])
                nav_bytes = navigation['extra_bytes']
            facts_ok, identity_ok = facts <= kept, identities <= identity_kept
            rows.append({'case': case['id'], 'mode': mode, 'factors': case['factors'], 'budget': case['budget'],
                'all_required': facts_ok and identity_ok, 'fact_coverage': facts_ok, 'identity_coverage': identity_ok,
                'raw_required_coverage': set(case['evaluator']['required_ids']) <= kept,
                'kept_ids': sorted(kept), 'missing_ids': sorted(facts-kept),
                'missing_identity_sources': sorted(identities-identity_kept),
                'prompt_bytes': len(canonical(sent)), 'body_bytes': stats['old_kept_bytes'],
                'navigation_bytes': nav_bytes, 'body_budget': case['budget']-nav_bytes,
                'charged_bytes': stats['old_kept_bytes']+nav_bytes, 'active': stats['active']})
            modes[mode] = {'messages': sent, 'sources': sources}
            if case['id'] in prior_prepared and not mode.endswith('_nav'):
                if modes[mode] != prior_prepared[case['id']]['modes'][mode]:
                    raise AssertionError('Old baseline inputs changed: '+case['id']+' '+mode)
        if case['id'] in live_ids:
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
        key = json.dumps([row['factors'], row['budget']], sort_keys=True)
        groups[key].append(row)
    aggregate = []
    for key, values in sorted(groups.items()):
        factors, budget = json.loads(key)
        arms = {}
        for mode in MODES:
            rr = [r for r in values if r['mode'] == mode]
            arms[mode] = {'n': len(rr), 'all_required': sum(r['all_required'] for r in rr),
                'facts_complete': sum(r['fact_coverage'] for r in rr),
                'identity_complete': sum(r['identity_coverage'] for r in rr),
                'mean_prompt_bytes': sum(r['prompt_bytes'] for r in rr)/len(rr)}
        aggregate.append({'factors': factors, 'budget': budget, 'arms': arms})
    save(output/'screen-summary.json', {'cases': len(cases), 'rows': len(rows),
        'old_cases_exact_input_regression': len(old), 'groups': aggregate,
        'new_provider_tokens': 0, 'live_case_ids': live_ids})
    trials = []
    rng = random.Random(2026110519)
    orders = {}
    for case_id in live_ids:
        order = list(MODES); rng.shuffle(order); orders[case_id] = order
    for repeat in (1, 2):
        for case_id in live_ids if repeat == 1 else list(reversed(live_ids)):
            order = orders[case_id] if repeat == 1 else list(reversed(orders[case_id]))
            for mode in order:
                trials.append({'id': f'{case_id}--r{repeat}--{mode}', 'case': case_id, 'mode': mode})
    validate_prepared(prepared, trials)
    config = load_config(); config.require_model()
    protocol = {
        'scope': '84 controlled synthetic continuations; 2 old development regressions and 4 new fixed condition templates; 7 arms and 2 repeats.',
        'model': config.model, 'base_url': config.base_url, 'tool_choice': TOOL_CHOICE,
        'max_response_tokens': 1200, 'max_requests_per_trial': 40,
        'continuation_max_calls': 4,
        'request_limits_note': 'Shared transport ceiling remains 40; the unchanged continuation runner enforces the stricter 4-call limit.',
        'budget_guard': 750000, 'max_requests': len(trials)*4,
        'network_error_policy': 'Stop entire batch on first infrastructure, protocol or tool error; no retry or fallback.',
        'official': official, 'source_hashes': hashes, 'trials': trials,
        'prepared_sha256': sha(output/'prepared.json'), 'screen_protocol_sha256': sha(output/'screen-protocol.json'),
        'rows_sha256': sha(output/'rows.json'), 'screen_summary_sha256': sha(output/'screen-summary.json'),
        'quality_metric': 'Exact answer match; four-response capped failures retain every billed token.',
        'token_metric': 'All provider input and output tokens including cached input and any failed requests.',
        'stability_scope': 'Paired repeat consistency only; 2 repeats of 1 seed per family do not establish statistical generalization.',
        'accepted_finish_reasons': ['stop', 'tool_calls'],
        'predecessor': str(predecessor.relative_to(ROOT)),
        'old_live_case_ids': list(OLD_LIVE), 'new_live_case_ids': live_ids[2:],
    }
    save(output/'protocol.json', protocol)
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Source changed while preparing: '+name)
        target = output/'code_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT/name).read_bytes())
    print(json.dumps({'status': 'prepared', 'cases': len(cases), 'trials': len(trials),
        'live_ids': live_ids, 'budget_guard': protocol['budget_guard'],
        'new_groups': [g for g in aggregate if 'family' in g['factors']]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
