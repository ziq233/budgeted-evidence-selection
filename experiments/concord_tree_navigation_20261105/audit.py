"""Independent audit of source-identity navigation and seven-arm continuations.

No model calls. New audit.json and analysis.json are written exclusively. A
stopped experiment is audited as stopped, including billed incomplete trials.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def verify_hashes(output, protocol):
    require(sha(output/'prepared.json') == protocol['prepared_sha256'], 'Prepared inputs hash mismatch')
    require(sha(output/'rows.json') == protocol['rows_sha256'], 'Screen row hash mismatch')
    require(sha(output/'screen-summary.json') == protocol['screen_summary_sha256'], 'Screen aggregate hash mismatch')
    require(sha(output/'screen-protocol.json') == protocol['screen_protocol_sha256'], 'Screen protocol hash mismatch')
    screen = read(output/'screen-protocol.json')
    require(sha(output/'fixtures.json') == screen['fixtures_sha256'], 'Fixture hash mismatch')
    counts = {}
    for label, manifest in [('live', protocol['source_hashes']), ('screen', screen['source_hashes'])]:
        for name, expected in manifest.items():
            path = (ROOT/name).resolve()
            require(path.is_relative_to(ROOT), 'Manifest path outside project')
            require(sha(path) == expected, 'Frozen source hash mismatch: '+name)
        counts[label] = len(manifest)
    official_root = ROOT/'reproductions/concord-migration-contract-20261013/upstream'
    manifest_path = official_root.parent/'source-manifest.json'
    require(sha(manifest_path) == protocol['official']['manifest_sha256'], 'Official manifest changed')
    manifest = read(manifest_path)
    for name, item in manifest['files'].items():
        require(sha(official_root/name) == item['sha256'], 'Official listed source changed: '+name)
    extras = sorted(str(p.relative_to(official_root)) for p in official_root.rglob('*')
                    if p.is_file() and str(p.relative_to(official_root)) not in manifest['files'])
    require(extras == protocol['official']['existing_cache_extras'], 'Official tree extras changed')
    counts['official'] = len(manifest['files'])
    return counts


BASE_MODES = ('stock', 'flat', 'tree', 'flat_complete')
NAV_MODES = ('flat_nav', 'tree_nav', 'flat_complete_nav')


def visible_title(text):
    titles = []
    for line in text.splitlines():
        if line.startswith('Title: '):
            title = line[7:].strip()
            require(bool(title), 'Empty visible title')
            titles.append(title)
        else:
            match = re.fullmatch(r'(Plan [A-Za-z]+): .+', line)
            if match:
                titles.append(match.group(1))
    return titles


def support_sets(fixture):
    ev = fixture['evaluator']; blocks = {b['id']:b for b in fixture['blocks']}
    facts = set(ev['fact_ids']) if 'fact_ids' in ev else {b for b in ev['required_ids'] if not b.endswith('-header')}
    identities = set(ev['identity_sources']) if 'identity_sources' in ev else {blocks[b]['source'] for b in ev['required_ids'] if b.endswith('-header')}
    require(facts <= set(blocks), 'Unknown evaluator fact IDs')
    return facts, identities, {blocks[b]['source'] for b in facts}


def verify_rows(output, cases):
    from experiments.concord_migration.transport import canonical
    fixtures = {f['id']:f for f in read(output/'fixtures.json')}
    rows = read(output/'rows.json'); seen = set(); aggregate = defaultdict(list)
    for row in rows:
        key = (row['case'],row['mode'])
        require(key not in seen, 'Duplicate screen row');seen.add(key)
        fixture = fixtures[row['case']]; blocks = {b['id']:b for b in fixture['blocks']}
        require(row['mode'] in BASE_MODES+NAV_MODES, 'Unknown screen mode')
        require(row['factors'] == fixture['factors'] and row['budget'] == fixture['budget'], 'Screen factor mismatch')
        kept = set(row['kept_ids']);require(kept <= set(blocks), 'Unknown kept block')
        facts, identities, _ = support_sets(fixture)
        identity_kept = {blocks[b]['source'] for b in kept if b.endswith('-header')}
        titles = {}
        for block in blocks.values():
            for title in visible_title(block['text']):
                require(block['source'] not in titles or titles[block['source']] == title, 'Fixture title ambiguity')
                titles[block['source']] = title
        extra = 0
        if row['mode'] in NAV_MODES:
            identity_kept.update(titles)
            extra = sum(len((' | '+title).encode()) for title in titles.values())
        facts_ok = facts <= kept; identity_ok = identities <= identity_kept
        require(row['fact_coverage'] == facts_ok and row['identity_coverage'] == identity_ok, 'Screen semantic coverage mismatch')
        require(row['all_required'] == (facts_ok and identity_ok), 'Combined screen coverage mismatch')
        require(row['raw_required_coverage'] == (set(fixture['evaluator']['required_ids']) <= kept), 'Raw required coverage mismatch')
        require(row['missing_ids'] == sorted(facts-kept), 'Missing fact IDs mismatch')
        require(row['missing_identity_sources'] == sorted(identities-identity_kept), 'Missing identity sources mismatch')
        body = sum(len(blocks[b]['text'].encode()) for b in kept)
        require(row['body_bytes'] == body, 'Retained body byte mismatch')
        require(row['navigation_bytes'] == extra and row['body_budget'] == fixture['budget']-extra, 'Navigation byte charge mismatch')
        require(row['charged_bytes'] == body+extra, 'Total selected byte charge mismatch')
        if row['mode'] != 'stock':
            require(body+extra <= fixture['budget'], 'Screen evidence budget exceeded')
        else:
            require(kept == set(blocks), 'Stock projection dropped original evidence')
        if row['case'] in cases:
            case = cases[row['case']]; messages = case['modes'][row['mode']]['messages']
            require(row['prompt_bytes'] == len(canonical(messages)), 'Live prepared prompt byte mismatch')
            parts = case['observation_parts']
            observed_kept = set()
            for entry in case['block_position_ids']:
                i,j = entry['position']; text = parts[str(i)][j]['text']
                if messages[i]['content'] == text:
                    observed_kept.add(entry['id'])
            require(observed_kept == kept, 'Live prepared bodies differ from retained-ID ledger')
        aggregate[json.dumps([row['factors'],row['budget']],sort_keys=True)].append(row)
    require(seen == {(f,mode) for f in fixtures for mode in BASE_MODES+NAV_MODES}, 'Incomplete offline screen')
    summary = read(output/'screen-summary.json')
    require(summary['cases'] == len(fixtures) and summary['rows'] == len(rows), 'Screen count mismatch')
    expected_groups = []
    for key, group in sorted(aggregate.items()):
        factors,budget = json.loads(key);arms = {}
        for mode in BASE_MODES+NAV_MODES:
            selected = [r for r in group if r['mode']==mode]
            arms[mode] = {'n':len(selected),'all_required':sum(r['all_required'] for r in selected),
                'facts_complete':sum(r['fact_coverage'] for r in selected),'identity_complete':sum(r['identity_coverage'] for r in selected),
                'mean_prompt_bytes':sum(r['prompt_bytes'] for r in selected)/len(selected)}
        expected_groups.append({'factors':factors,'budget':budget,'arms':arms})
    require(summary['groups'] == expected_groups, 'Offline aggregate recomputation mismatch')
    return {'fixtures':len(fixtures),'rows_recomputed':len(rows),'groups_recomputed':len(expected_groups),
            'coverage_definition':'Required fact bodies plus source identity; navigation supplies identity only, not omitted factual clauses.'}


def verify_navigation(output, cases):
    """Independently rebuild title directory from official visible observations."""
    fixtures = {c['id']: c for c in read(output/'fixtures.json')}
    old = {c['id']: c for c in read(ROOT/'runs/concord-tree-synthetic-20261105-v1/prepared.json')}
    checks = []
    for case_id, case in cases.items():
        modes = case['modes']
        require(set(modes) == set(BASE_MODES+NAV_MODES), 'Unexpected comparison arms')
        stock = modes['stock']['messages']
        source_text = modes['stock']['sources']
        for mode in BASE_MODES+NAV_MODES:
            require(modes[mode]['sources'] == source_text, 'Arms have different source access')
        if case_id in old:
            for mode in BASE_MODES:
                require(modes[mode] == old[case_id]['modes'][mode], 'Old reference input was modified')
        parts = {int(i): entries for i, entries in case['observation_parts'].items()}
        ids = {tuple(p['position']): p['id'] for p in case['block_position_ids']}
        block_map = {b['id']: b for b in fixtures[case_id]['blocks']}
        titles, versions = {}, {}
        for i, entries in parts.items():
            require(''.join(p['text'] for p in entries) == stock[i]['content'], 'Official observation-body mismatch')
            for j, part in enumerate(entries):
                if part['scope'] is None:
                    continue
                sources = part['scope']['sources']
                require(len(sources) == 1, 'Ambiguous navigation provenance')
                source, version = sources[0]
                require(source in source_text and bool(version), 'Missing source/version')
                require(source not in versions or versions[source] == version, 'Mixed current source versions')
                versions[source] = version
                fixture = block_map[ids[i,j]]
                require(fixture['source'] == source, 'Observed block source differs from fixture')
                require(part['text'].rstrip('\n') == fixture['text'].rstrip('\n'), 'Observed block text differs from fixture')
                for title in visible_title(part['text']):
                    require(source not in titles or titles[source] == title, 'Conflicting observed identities')
                    titles[source] = title
        require(set(titles) == set(source_text) == set(versions), 'Incomplete observed identity directory')
        index = max(i for i,m in enumerate(stock) if m['role'] == 'tool')
        old_inventory = 'Available current sources:\n'+'\n'.join(sorted(source_text))
        content = 'Available current sources:\n'+'\n'.join(f'{s} | {titles[s]}' for s in sorted(source_text))
        require(stock[index]['content'] == old_inventory, 'Unexpected original inventory')
        extra = len(content.encode())-len(old_inventory.encode())
        require(extra >= 0, 'Navigation increment unexpectedly negative')
        expected = {'titles': titles, 'versions': versions, 'inventory_index': index,
                    'content': content, 'extra_bytes': extra}
        require(case['navigation'] == expected, 'Saved navigation differs from observed headers')
        for mode in NAV_MODES:
            messages = modes[mode]['messages']
            require(messages[index]['content'] == content, 'Navigation arms differ in directory')
            require(len(messages) == len(stock), 'Navigation altered history length')
            for i, original in enumerate(stock):
                require({k:v for k,v in messages[i].items() if k!='content'} == {k:v for k,v in original.items() if k!='content'},
                        'Navigation changed tool IDs or roles')
                if original['role'] not in ('tool','system'):
                    require(messages[i] == original, 'Navigation changed question or assistant history')
        checks.append({'case':case_id,'observed_sources':len(titles),'navigation_bytes':extra,
                       'old_reference_inputs_identical':case_id in old})
    return checks


def group_summary(rows):
    out = {}
    for mode in sorted({r['mode'] for r in rows}):
        rr = [r for r in rows if r['mode'] == mode]
        out[mode] = {'n': len(rr), 'correct': sum(r['correct'] for r in rr),
            'incomplete': sum(r['incomplete'] for r in rr),
            'requests': sum(r['requests'] for r in rr),
            'total_tokens': sum(r['total_tokens'] for r in rr),
            'source_reads': sum(r['source_reads'] for r in rr)}
    return out


CONTRASTS = (
    ('tree_nav', 'stock'), ('tree_nav', 'tree'),
    ('tree_nav', 'flat_nav'), ('tree_nav', 'flat_complete_nav'),
    ('tree_nav', 'flat_complete'), ('flat_nav', 'flat'),
    ('flat_complete_nav', 'flat_complete'), ('tree', 'stock'),
    ('tree', 'flat'), ('tree', 'flat_complete'),
)


def paired(rows):
    by_key = {(r['case'], r['repeat'], r['mode']): r for r in rows}
    report = {}
    for candidate, control in CONTRASTS:
        pairs = [(r, by_key[(r['case'], r['repeat'], control)]) for r in rows
                 if r['mode'] == candidate and (r['case'], r['repeat'], control) in by_key]
        candidate_tokens = sum(a['total_tokens'] for a, _ in pairs)
        base_tokens = sum(b['total_tokens'] for _, b in pairs)
        report[candidate+'_vs_'+control] = {'candidate':candidate,'control':control,
            'paired_trials': len(pairs), 'distinct_cases': len({a['case'] for a, _ in pairs}),
            'candidate_total_tokens': candidate_tokens, 'control_total_tokens': base_tokens,
            'token_saving_fraction': (base_tokens-candidate_tokens)/base_tokens if base_tokens else None,
            'candidate_correct_control_wrong': sum(a['correct'] and not b['correct'] for a,b in pairs),
            'control_correct_candidate_wrong': sum(b['correct'] and not a['correct'] for a,b in pairs),
            'candidate_lower_token_pairs':sum(a['total_tokens']<b['total_tokens'] for a,b in pairs),
            'candidate_more_token_pairs':sum(a['total_tokens']>b['total_tokens'] for a,b in pairs),
            'candidate_incomplete':sum(a['incomplete'] for a,_ in pairs),
            'control_incomplete':sum(b['incomplete'] for _,b in pairs)}
    return report


def analyze(rows, cases, planned):
    factors=defaultdict(list);repeats=defaultdict(list);cells=defaultdict(list)
    for row in rows:
        repeats[row['repeat']].append(row)
        cells[row['case']].append(row)
        for key,value in cases[row['case']]['factors'].items():
            factors[(key,str(value))].append(row)
    relevant=sorted({t['case'] for t in planned});equality=[]
    for case_id in relevant:
        modes=cases[case_id]['modes']
        equality.append({'case':case_id,'contrasts':{
            a+'_vs_'+b:modes[a]['messages']==modes[b]['messages'] for a,b in CONTRASTS}})
    return {'scope':'Synthetic controlled development conditions; old examples and new templates reported separately, not natural-task generalization.',
        'completed_trial_count':len(rows),'planned_trial_count':len(planned),
        'all_planned_trials_have_metrics':len(rows)==len(planned),
        'overall':{'arms':group_summary(rows),'contrasts':paired(rows)},
        'per_repeat':{str(k):{'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(repeats.items())},
        'per_factor':[{'factor':k[0],'value':k[1],'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(factors.items())],
        'per_cell':[{'case':k,'factors':cases[k]['factors'],'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(cells.items())],
        'initial_projection_equality':equality,
        'cost_note':'All provider input/output count, including directory, recovery, cached input and failed/capped requests. Constructed prefix has no measured model-generation cost.',
        'attribution_note':'Equal initial inputs with different later actions do not show a policy effect; extra navigation may help simple controls equally.'}


def consistency(rows, cases, planned):
    keyed={(r['case'],r['repeat'],r['mode']):r for r in rows};conditions=[]
    for case_id in sorted({r['case'] for r in planned}):
        contrasts={}
        for candidate,control in CONTRASTS:
            pairs=[]
            for repeat in (1,2):
                a=keyed.get((case_id,repeat,candidate));b=keyed.get((case_id,repeat,control))
                if a is None or b is None:continue
                pairs.append({'repeat':repeat,'candidate_correct':a['correct'],'control_correct':b['correct'],
                    'candidate_tokens':a['total_tokens'],'control_tokens':b['total_tokens'],
                    'candidate_reads':a['source_reads'],'control_reads':b['source_reads'],
                    'saving_fraction':(b['total_tokens']-a['total_tokens'])/b['total_tokens']})
            complete=len(pairs)==2
            contrasts[candidate+'_vs_'+control]={
                'pairs':pairs,'both_repeats_complete':complete,
                'both_correct_and_lower_tokens_twice':complete and all(p['candidate_correct'] and p['control_correct'] and p['saving_fraction']>0 for p in pairs),
                'same_initial_model_input':cases[case_id]['modes'][candidate]['messages']==cases[case_id]['modes'][control]['messages']}
        conditions.append({'case':case_id,'factors':cases[case_id]['factors'],'contrasts':contrasts})
    return {'definition':'Both arms strictly correct and candidate token savings positive in both repeats; descriptive within-batch consistency, not a statistical stability result.',
        'cases':conditions,'consistent_conditions':{a+'_vs_'+b:[c['case'] for c in conditions if c['contrasts'][a+'_vs_'+b]['both_correct_and_lower_tokens_twice']] for a,b in CONTRASTS},
        'limitations':['Two repeats do not establish stability across inputs, wording or models.',
                       'All outcome-independent scheduled examples remain in aggregate results.']}


def run(output):
    output = Path(output)
    require(not (output/'audit.json').exists() and not (output/'analysis.json').exists(), 'Audit outputs already exist')
    protocol = read(output/'protocol.json')
    named_choice = {'type': 'function', 'function': {'name': 'next_action'}}
    require(protocol.get('tool_choice') == named_choice, 'Named-tool protocol is missing')
    counts = verify_hashes(output, protocol)
    # Imported only after verifying the frozen producer and its dependencies.
    from experiments.concord_tree_named_v3_20261105.live import CONTRACT, TOOLS, MAX_CALLS
    from experiments.concord_migration.transport import canonical, strict_usage, _strict_json
    from experiments.concord_tree_named_v3_20261105.transport import parse_named_message as _parse_message
    cases = {c['id']: c for c in read(output/'prepared.json')}
    navigation_checks = verify_navigation(output, cases)
    screen_checks = verify_rows(output, cases)
    planned = protocol['trials']
    failure = read(output/'failure.json') if (output/'failure.json').exists() else None
    summary = read(output/'summary.json') if (output/'summary.json').exists() else None
    require((failure is not None) != (summary is not None), 'Need exactly one terminal summary or failure record')
    usage = read(output/'usage.json')
    require((failure is not None) == bool(usage['failed']), 'Terminal failure status disagrees with ledger')
    totals = {'requests': 0, 'responses': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
              'total_tokens': 0, 'cached_tokens': 0}
    complete_rows, partial_rows, error_records = [], [], []
    expected_request_number = 1
    for trial in planned:
        folder = output/'trials'/trial['id']
        if not folder.exists():
            continue
        case = cases[trial['case']]
        prepared = case['modes'][trial['mode']]
        requests, responses = lines(folder/'requests.jsonl'), lines(folder/'responses.jsonl')
        errors = lines(folder/'api_errors.jsonl')
        totals['requests'] += len(requests)
        totals['responses'] += len(responses)
        require(len(responses) <= len(requests), 'More responses than requests')
        require(len(requests) <= MAX_CALLS, 'Trial exceeded continuation request cap')
        messages = copy.deepcopy(prepared['messages']); messages[0]['content'] += CONTRACT
        answer, reads, protocol_problem = None, [], None
        trial_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, 'cached_tokens': 0}
        for index, request in enumerate(requests):
            require(answer is None and protocol_problem is None, 'Trial continued after terminal answer or protocol failure')
            require(request['request_number'] == expected_request_number, 'Global request sequence mismatch')
            expected_request_number += 1
            require(request['trial_request_number'] == index+1, 'Trial request sequence mismatch')
            payload = {'model': protocol['model'], 'messages': messages, 'tools': TOOLS,
                'temperature': 0, 'enable_thinking': False, 'parallel_tool_calls': False,
                'stream': False, 'max_tokens': protocol['max_response_tokens'], 'tool_choice': named_choice}
            require(request['payload'] == payload, 'Request payload differs from reconstructed continuation')
            encoded = canonical(payload)
            require(request['payload_sha256'] == hashlib.sha256(encoded).hexdigest(), 'Request payload hash mismatch')
            require(request['serialized_bytes'] == len(encoded), 'Request byte count mismatch')
            if index >= len(responses):
                require(failure is not None and index == len(requests)-1, 'Unanswered request without terminal failure')
                continue
            response = responses[index]
            require(response['request_number'] == request['request_number'] and response['trial_request_number'] == index+1,
                    'Response sequence mismatch')
            raw = response['raw_response'].encode()
            require(hashlib.sha256(raw).hexdigest() == response['raw_response_sha256'], 'Response raw hash mismatch')
            require(len(raw) == response['raw_response_bytes'], 'Response raw byte count mismatch')
            try:
                body = _strict_json(response['raw_response'])
                require(body == response.get('response'), 'Parsed response differs from saved response')
                cached = strict_usage(body.get('usage'))
            except (ValueError, TypeError, AttributeError) as exc:
                protocol_problem = type(exc).__name__
                require(failure is not None and index == len(requests)-1, 'Invalid response without terminal failure')
                continue
            for key, source_key in [('prompt_tokens', 'prompt_tokens'), ('completion_tokens', 'completion_tokens'),
                                    ('total_tokens', 'total_tokens')]:
                trial_usage[key] += body['usage'][source_key]
                totals[key] += body['usage'][source_key]
            trial_usage['cached_tokens'] += cached; totals['cached_tokens'] += cached
            try:
                calls, content, finish = _parse_message(body, TOOLS)
                if len(calls) != 1:
                    raise ValueError('Expected exactly one call')
                call = calls[0]
                if call['name'] != 'next_action' or set(call['arguments']) != {'action', 'path', 'value'}:
                    raise ValueError('Expected exactly the next_action wrapper fields')
                messages.append({'role': 'assistant', 'content': content or None,
                    'tool_calls': [{'id': call['id'], 'type': 'function', 'function': {
                        'name': call['name'], 'arguments': canonical(call['arguments']).decode()}}]})
                if call['arguments']['action'] == 'answer':
                    if call['arguments']['path'] is not None or not isinstance(call['arguments']['value'], str):
                        raise ValueError('Invalid answer arguments')
                    answer = call['arguments']['value']
                    messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                     'name': 'next_action', 'content': 'Answer submitted.'})
                else:
                    if call['arguments']['action'] != 'read_source' or call['arguments']['value'] is not None:
                        raise ValueError('Invalid read arguments')
                    path = call['arguments']['path']
                    if not isinstance(path, str) or path not in prepared['sources']:
                        raise ValueError('Unknown source')
                    reads.append(path)
                    messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                     'name': 'next_action', 'content': prepared['sources'][path]})
            except (ValueError, TypeError, KeyError) as exc:
                protocol_problem = type(exc).__name__
                require(failure is not None and index == len(requests)-1, 'Protocol failure without terminal stop')
        repeat = re.fullmatch(re.escape(trial['case'])+r'--r([1-9]\d*)--'+re.escape(trial['mode']), trial['id'])
        require(repeat is not None, 'Unrecognized frozen repeat identifier')
        metrics_path = folder/'metrics.json'
        if metrics_path.exists():
            require(protocol_problem is None and len(responses) == len(requests), 'Metrics exist for invalid response trial')
            require(answer is not None or len(requests) == MAX_CALLS, 'Incomplete trial ended before cap')
            expected = {**trial, 'answer': answer, 'expected_answer': case['expected_answer'],
                'correct': answer is not None and answer.strip() == case['expected_answer'].strip(),
                'incomplete': answer is None, 'read_sources': reads, 'source_reads': len(reads),
                'requests': len(responses), **trial_usage,
                'uncached_prompt_tokens': trial_usage['prompt_tokens']-trial_usage['cached_tokens']}
            require(read(metrics_path) == expected, 'Trial metrics do not reconcile')
            require(read(folder/'final-messages.json') == messages, 'Final message continuation mismatch')
            complete_rows.append({**expected, 'repeat': int(repeat.group(1))})
        else:
            require(failure is not None and failure['trial'] == trial, 'Missing metrics outside failed trial')
            partial_rows.append({**trial, 'requests': len(requests), 'responses': len(responses),
                                 **trial_usage, 'protocol_problem': protocol_problem})
        error_records.append({'trial': trial['id'], 'transport_error_records': len(errors)})
    fields = {'attempted_requests': 'requests', 'responses': 'responses',
              'reported_prompt_tokens': 'prompt_tokens', 'reported_completion_tokens': 'completion_tokens',
              'reported_total_tokens': 'total_tokens', 'reported_cached_tokens': 'cached_tokens'}
    for key, total_key in fields.items():
        require(usage[key] == totals[total_key], 'Global usage mismatch: '+key)
    require(usage['reported_uncached_prompt_tokens'] == totals['prompt_tokens']-totals['cached_tokens'],
            'Global uncached input mismatch')
    require(totals['prompt_tokens']+totals['completion_tokens'] == totals['total_tokens'], 'Global token arithmetic mismatch')
    require(totals['requests'] <= protocol['max_requests'], 'Global request cap exceeded')
    require(totals['total_tokens'] <= protocol['budget_guard'], 'Global token guard exceeded')
    if summary is not None:
        require(len(complete_rows) == len(planned) and not partial_rows, 'Completed summary has missing trials')
        canonical_rows = [{k:v for k,v in r.items() if k != 'repeat'} for r in complete_rows]
        require(summary['trials'] == canonical_rows, 'Summary trial rows mismatch')
        for mode, arm in summary['arms'].items():
            rr = [r for r in complete_rows if r['mode'] == mode]
            for key, value in arm.items():
                require(sum(r[key] for r in rr) == value, 'Summary arm mismatch: '+mode+'/'+key)
        require(summary['usage'] == usage, 'Summary usage differs from ledger')
    else:
        canonical_rows = [{k:v for k,v in r.items() if k != 'repeat'} for r in complete_rows]
        require(failure['completed'] == canonical_rows, 'Failure completed rows mismatch')
    analysis = analyze(complete_rows, cases, planned)
    analysis['paid_partial_trials'] = partial_rows
    analysis['within_batch_consistency'] = consistency(complete_rows, cases, planned)
    analysis['navigation_provenance'] = navigation_checks
    fixtures = {f['id']:f for f in read(output/'fixtures.json')}
    analysis['source_read_diagnostics'] = [
        {'case':r['case'],'repeat':r['repeat'],'mode':r['mode'],
         'read_sources':r['read_sources'],
         'reads_outside_required_fact_sources':sum(p not in support_sets(fixtures[r['case']])[2] for p in r['read_sources']),
         'note':'Evaluator-only diagnostic; a non-support source read may still be used to identify a source. These labels were never exposed online.'}
        for r in complete_rows]
    audit = {'status': 'passed_completed_run' if summary is not None else 'passed_stopped_run',
        'experiment_completed': summary is not None, 'planned_trials': len(planned),
        'trials_with_metrics': len(complete_rows), 'partial_trials': partial_rows,
        'frozen_hashes_verified': counts, 'ledger_totals': totals,
        'navigation_provenance': navigation_checks,
        'offline_screen_recomputation': screen_checks,
        'transport_errors': sum(r['transport_error_records'] for r in error_records),
        'provider_accounting_complete': usage['accounting_complete'],
        'checks': ['Frozen source and fixture hashes', 'Exact initial and continued model inputs',
                   'Named next_action tool_choice in every exact request; one structured call per response',
                   'Raw provider finish_reason retained; only stop/tool_calls accepted for complete named calls',
                   'Tool contract and complete current source responses', 'Request and response hashes',
                   'Strict answer scoring', 'All provider usage and incomplete trial costs'],
        'model_calls_by_audit': 0,
        'limitations': ['Controlled synthetic continuation, not the native complete Concord agent loop.',
                       'Original seeded reading history has no measured model generation cost.',
                       'Factor variants and repeated runs do not establish independent task generalization.',
                       'Total tokens do not directly imply monetary cost or latency improvements.']}
    verify_hashes(output, protocol)
    save(output/'analysis.json', analysis)
    save(output/'audit.json', audit)
    print(json.dumps({'status':audit['status'], 'trials_with_metrics':len(complete_rows),
                      'reported_total_tokens':totals['total_tokens'], 'analysis':analysis['overall']}, ensure_ascii=False))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
