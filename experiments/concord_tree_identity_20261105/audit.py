"""Independent audit of public identity matching and six-arm continuations.

No model calls. New audit.json and analysis.json are written exclusively. A
stopped experiment is audited as stopped, including billed incomplete trials.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import unicodedata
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


BASE_MODES = ('stock',)
NAV_MODES = ('flat_complete_nav', 'tree_nav', 'title_complete_nav', 'identity_complete_nav', 'identity_tree_nav')


def normalized_words(text):
    return tuple(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold()))


def has_phrase(words, phrase):
    needle = normalized_words(phrase)
    return bool(needle) and any(words[i:i+len(needle)] == needle for i in range(len(words)-len(needle)+1))


def public_metadata(blocks):
    titles, aliases = {}, {}
    for block in blocks:
        source = block['source']
        for line in block['text'].splitlines():
            if line.startswith('Title: '):
                title = line[7:].strip()
                require(bool(title) and (source not in titles or titles[source] == title), 'Missing/conflicting public title')
                titles[source] = title
            if line.startswith('Aliases: '):
                values = [a.strip() for a in line[9:].split(';')]
                require(bool(values) and all(values) and len(values) == len(set(values)), 'Malformed public aliases')
                require(source not in aliases or aliases[source] == values, 'Conflicting public aliases')
                aliases[source] = values
    sources = {b['source'] for b in blocks}
    require(set(titles) == set(aliases) == sources, 'Incomplete visible source identities')
    return titles, aliases


def support_sets(fixture):
    ev = fixture['evaluator']; blocks = {b['id']:b for b in fixture['blocks']}
    facts, decisions, identities = set(ev['fact_ids']), set(ev['decision_ids']), set(ev['identity_sources'])
    require(facts | decisions <= set(blocks), 'Unknown evaluator support IDs')
    return facts, decisions, identities, {blocks[b]['source'] for b in facts | decisions}


def verify_stimuli(fixtures):
    # Domain-specific parsing is evaluation only, never used by any selector.
    patterns = {
        'queue_config': (r'The parallel-job limit is (\d+)\.', r'The retry delay is (\d+) seconds', 'parallel_jobs', 'retry_seconds'),
        'library_rules': (r'The simultaneous-loan limit is (\d+) items', r'A permitted renewal extends the due date by (\d+) days', 'loan_items', 'renewal_days'),
        'venue_booking': (r'The attendee limit is (\d+) people', r'The setup allowance is (\d+) minutes', 'attendees', 'setup_minutes'),
    }
    corpora = {}; descriptor_count = 0
    for fixture in fixtures.values():
        blocks = {b['id']:b for b in fixture['blocks']}; ev = fixture['evaluator']; f = fixture['factors']
        key = (f['domain'], fixture['seed'])
        corpus = (fixture['blocks'],fixture['sources'])
        require(key not in corpora or corpora[key] == corpus, 'Public corpus differs by query role, structure, reference or budget')
        corpora[key] = corpus
        titles, aliases = public_metadata(fixture['blocks']); words = normalized_words(fixture['question'])
        source_blocks = defaultdict(dict)
        for block in blocks.values():
            source_blocks[block['source']][block['id'].rsplit('-',1)[1]] = block
        require(all(set(parts) == {'header','scope','a','b'} for parts in source_blocks.values()), 'Unexpected source layout')
        targets = ev['query_target_sources']; expected_n = 2 if f['structure']=='paired' else 1
        require(len(targets) == len(set(targets)) == expected_n and set(targets) <= set(source_blocks), 'Invalid query targets')
        expected_facts = {source_blocks[targets[0]]['a']['id']}
        if f['structure'] != 'sparse':
            expected_facts.add(source_blocks[targets[-1]]['b']['id'])
        facts, decisions, identities, _ = support_sets(fixture)
        require(facts == expected_facts, 'Fact support does not match target structure')
        if f['reference'] == 'descriptive':
            descriptor_count += 1
            require(not identities and decisions == {source_blocks[s]['scope']['id'] for s in targets}, 'Descriptive support lacks decision bodies')
            require(not any(has_phrase(words, phrase) for source in titles for phrase in [titles[source],*aliases[source]]), 'Descriptive query leaks a title or alias')
            attrs = {}
            for source, parts in source_blocks.items():
                match = re.search(r'Applicability: ([^;=]+) = ([^;]+); ([^.=]+) = ([^.]+)\.',parts['scope']['text'])
                require(match is not None, 'Cannot parse public applicability attributes')
                attrs[source] = {match[1].strip():match[2].strip(),match[3].strip():match[4].strip()}
            constraints = ev['descriptor_constraints']
            require([c['source'] for c in constraints] == targets, 'Descriptor target order differs')
            for c in constraints:
                terms = c['attributes']; require(len(terms)==2 and attrs[c['source']] == terms, 'Descriptor differs from public applicability')
                matched = [source for source,a in attrs.items() if all(a.get(k)==v for k,v in terms.items())]
                require(matched == [c['source']], 'Descriptor does not uniquely locate a source')
                require(all(sum(a.get(k)==v for a in attrs.values()) > 1 for k,v in terms.items()), 'One descriptor attribute uniquely identifies target')
                require(all(has_phrase(words,v) for v in terms.values()), 'Query omits descriptor value')
        else:
            require(f['reference'] in ('exact','alias') and not decisions and identities == set(targets), 'Invalid named-reference support')
            require(not ev['descriptor_constraints'], 'Unexpected named-reference descriptor labels')
            for target in targets:
                options = [titles[target]] if f['reference']=='exact' else aliases[target]
                require(any(has_phrase(words, phrase) for phrase in options), 'Query does not contain declared public reference')
        required = facts | decisions | {source_blocks[s]['header']['id'] for s in identities}
        require(set(ev['required_ids']) == required, 'Raw required support differs from semantic components')
        pa,pb,ka,kb = patterns[f['domain']]
        ma = re.search(pa,source_blocks[targets[0]]['a']['text'])
        mb = re.search(pb,source_blocks[targets[-1]]['b']['text'])
        require(ma is not None and mb is not None, 'Cannot independently parse numeric answer')
        expected = ka+'='+ma[1]
        if f['structure'] != 'sparse': expected += '; '+kb+'='+mb[1]
        require(ev['answer'] == expected, 'Expected answer differs from public numeric facts')
    return {'shared_public_corpora':len(corpora),'descriptive_cases_checked':descriptor_count,'answers_recomputed':len(fixtures)}


def verify_navigation(output, cases):
    fixtures = {c['id']: c for c in read(output/'fixtures.json')}
    require(set(cases) == set(fixtures), 'Prepared inputs must cover every offline fixture')
    checks = []
    for case_id, case in cases.items():
        modes = case['modes']; fixture = fixtures[case_id]
        require(set(modes) == set(BASE_MODES+NAV_MODES), 'Unexpected comparison arms')
        require(case['question'] == fixture['question'] and case['expected_answer'] == fixture['evaluator']['answer']
                and case['budget'] == fixture['budget'] and case['factors'] == fixture['factors'] and case['seed'] == fixture['seed'], 'Prepared case differs from fixture')
        stock = modes['stock']['messages']; source_text = modes['stock']['sources']
        require([m['content'] for m in stock if m['role']=='user'] == [fixture['question']], 'Model query differs from public question')
        expected_sources = defaultdict(str)
        for block in fixture['blocks']:
            expected_sources[block['source']] += block['text'].rstrip('\n')+'\n'
        require(source_text == dict(expected_sources), 'Current read sources differ from public corpus')
        for mode in BASE_MODES+NAV_MODES:
            require(modes[mode]['sources'] == source_text, 'Arms have different source access')
        parts = {int(i): entries for i, entries in case['observation_parts'].items()}
        ids = {tuple(p['position']): p['id'] for p in case['block_position_ids']}
        block_map = {b['id']: b for b in fixture['blocks']}; observed = []; versions = {}
        managed_positions = set()
        for i, entries in parts.items():
            require(''.join(p['text'] for p in entries) == stock[i]['content'], 'Official observation-body mismatch')
            for j, part in enumerate(entries):
                if part['scope'] is None: continue
                sources = part['scope']['sources']; require(len(sources)==1, 'Ambiguous navigation provenance')
                source, version = sources[0]
                require(source in source_text and bool(version), 'Missing source/version')
                require(source not in versions or versions[source] == version, 'Mixed current source versions')
                require(version == hashlib.sha256(source_text[source].encode()).hexdigest(), 'Current version differs from exact source bytes')
                versions[source] = version; managed_positions.add((i,j))
                original = block_map[ids[i,j]]
                require(original['source'] == source and part['text'].rstrip('\n') == original['text'].rstrip('\n'), 'Observed block differs from public fixture')
                observed.append({'source':source,'text':part['text']})
        require(set(ids) == managed_positions and set(ids.values()) == set(block_map), 'Missing or extra managed fixture positions')
        titles, aliases = public_metadata(observed)
        require(set(titles) == set(source_text) == set(versions), 'Incomplete observed identities')
        index = max(i for i,m in enumerate(stock) if m['role']=='tool')
        old = 'Available current sources:\n'+'\n'.join(sorted(source_text))
        content = 'Available current sources:\n'+'\n'.join(
            f'{source} | Title: {titles[source]} | Aliases: {"; ".join(aliases[source])}' for source in sorted(source_text))
        require(stock[index]['content'] == old, 'Unexpected stock inventory')
        expected = {'titles':titles,'aliases':aliases,'versions':versions,'inventory_index':index,
                    'content':content,'extra_bytes':len(content.encode())-len(old.encode())}
        require(case['navigation'] == expected, 'Navigation differs from public observations')
        for mode in NAV_MODES:
            messages = modes[mode]['messages']
            require(messages[index]['content'] == content, 'Navigation directory differs across arms')
            require(len(messages) == len(stock), 'Navigation altered history length')
            for i, original in enumerate(stock):
                require({k:v for k,v in messages[i].items() if k!='content'} == {k:v for k,v in original.items() if k!='content'}, 'Navigation changed roles or tool protocol')
                if original['role'] not in ('system','tool'):
                    require(messages[i] == original, 'Navigation changed question or assistant history')
        checks.append({'case':case_id,'observed_sources':len(titles),'public_aliases':sum(map(len,aliases.values())),
                       'navigation_bytes':expected['extra_bytes']})
    return checks


STOP_WORDS = frozenset('a an the is are was were be been being to of in on at by '
    'for with from and or as this that these those it its what which who whom '
    'when where how did does do has have had'.split())


def independent_scores(candidates, question):
    def words(text):
        return [w for w in re.findall(r'\w+',text.casefold()) if w not in STOP_WORDS]
    documents = [Counter(words(c['text'])) for c in candidates]
    query = sorted(set(words(question))); n = len(documents)
    df = Counter(term for doc in documents for term in doc)
    mean_length = sum(sum(doc.values()) for doc in documents)/n if n else 1
    scores = []
    for doc in documents:
        length = sum(doc.values()); score = 0.0
        for term in query:
            tf = doc[term]
            if tf:
                idf = math.log(1+(n-df[term]+.5)/(df[term]+.5))
                score += idf*tf*2.2/(tf+1.2*(.25+.75*length/mean_length))
        scores.append(score)
    return scores


def independent_matches(question, navigation, include_aliases):
    query = normalized_words(question); found = defaultdict(list)
    for source in sorted(navigation['titles']):
        identities = [('title',navigation['titles'][source])]
        if include_aliases: identities += [('alias',a) for a in navigation['aliases'][source]]
        for kind, text in identities:
            tokens = normalized_words(text)
            for left in range(len(query)-len(tokens)+1):
                right = left+len(tokens)
                if query[left:right] == tokens:
                    row = {'source':source,'kind':kind,'text':text,'normalized_tokens':list(tokens),'query_token_span':[left,right]}
                    if row not in found[left,right]: found[left,right].append(row)
    occupied = set(); result = defaultdict(list)
    for left,right in sorted(found,key=lambda span:(span[0]-span[1],span[0],span[1])):
        positions = set(range(left,right))
        if occupied & positions: continue
        occupied |= positions
        for row in sorted(found[left,right],key=lambda r:(r['source'],r['kind'],r['text'])):
            result[row['source']].append({k:v for k,v in row.items() if k!='source'})
    return dict(sorted(result.items()))


def independent_selection(case):
    from experiments.concord_migration.transport import canonical
    from experiments.concord_demand.projection import GUIDE
    stock = case['modes']['stock']['messages']; nav = case['navigation']; newest = nav['inventory_index']
    parts = {int(i):entries for i,entries in case['observation_parts'].items()}; candidates=[]
    for i, entries in sorted(parts.items()):
        for j, part in enumerate(entries):
            if i==newest or part['scope'] is None or not part['text']: continue
            candidates.append({'position':(i,j),'text':part['text'],'bytes':len(part['text'].encode()),
                               'scope':part['scope'],'branch':canonical(part['scope']).decode()})
    query = '\n'.join(m['content'] for m in stock if m['role']=='user')
    scores = independent_scores(candidates,query); available={c['position'] for c in candidates}
    groups=defaultdict(list)
    for k,c in enumerate(candidates): groups[c['branch']].append(k)
    def block_rank(k): return (-scores[k],-candidates[k]['position'][0],candidates[k]['position'][1])
    results={}
    for mode in BASE_MODES+NAV_MODES:
        directory_bytes = 0 if mode=='stock' else nav['extra_bytes']; body_budget=case['budget']-directory_bytes
        require(body_budget>=0,'Directory exceeds evidence budget')
        matches={}; diagnostics=[]; order=[]
        if mode=='title_complete_nav': matches=independent_matches(query,nav,False)
        if mode in ('identity_complete_nav','identity_tree_nav'): matches=independent_matches(query,nav,True)
        if mode=='stock':
            kept=available.copy(); used=sum(c['bytes'] for c in candidates)
        else:
            tree=mode in ('tree_nav','identity_tree_nav')
            for branch,indices in groups.items():
                ordered=sorted(indices,key=block_rank); source,version=candidates[indices[0]]['scope']['sources'][0]
                top=sorted((scores[k] for k in indices),reverse=True)[:3]; mean=sum(top)/len(top)
                base=(-mean,-max(candidates[k]['position'][0] for k in indices),branch) if tree else block_rank(ordered[0])
                rank=(source not in matches,*base)
                diagnostics.append({'branch':branch,'source':source,'version':version,
                    'aggregation':'mean_top3' if tree else 'max_block','identity_matched':source in matches,
                    'max_score':scores[ordered[0]],'mean_top3_score':mean,'rank_key':list(rank),
                    'candidate_indices':ordered,'positions':[list(candidates[k]['position']) for k in ordered]})
            diagnostics.sort(key=lambda d:tuple(d['rank_key']))
            order=[k for d in diagnostics for k in d['candidate_indices']]
            kept=set(); used=0
            for k in order:
                c=candidates[k]
                if used+c['bytes']<=body_budget: kept.add(c['position']);used+=c['bytes']
        omitted=available-kept; messages=copy.deepcopy(stock)
        for i,entries in parts.items():
            hidden=[p for j,p in enumerate(entries) if (i,j) in omitted]
            if hidden:
                sources=sorted({source for p in hidden for source,_ in p['scope']['sources']})
                messages[i]['content']=''.join(p['text'] for j,p in enumerate(entries) if (i,j) not in omitted)+'\n[Not loaded from: '+'; '.join(sources)+']\n'
        if omitted: messages[0]['content']+=GUIDE
        if mode!='stock': messages[newest]['content']=nav['content']
        expected={'method':mode,'navigation':nav,'navigation_bytes':directory_bytes,'body_budget':body_budget,
            'budget_old_evidence_bytes':body_budget,'shared_budget':case['budget'],'charged_bytes':used+directory_bytes,
            'newest_tool_index':newest,'candidate_blocks':len(candidates),'source_branches':len(groups),
            'old_available_bytes':sum(c['bytes'] for c in candidates),'old_kept_bytes':used,
            'kept_positions':[list(x) for x in sorted(kept)],'omitted_positions':[list(x) for x in sorted(omitted)],
            'active':bool(omitted),'identity_matches':matches,'ranking_diagnostics':diagnostics,
            'scores':scores if mode!='stock' else [],'traversal_order':order,
            'stock_bytes':len(canonical(stock)),'projected_bytes':len(canonical(messages))}
        require(case['modes'][mode]['messages']==messages,'Actual projection differs from independently ranked/rendered messages')
        stats=case['modes'][mode]['statistics']
        for key,value in expected.items():
            require(stats[key]==value,'Projection statistic differs from independent reconstruction: '+case['id']+'/'+mode+'/'+key)
        results[mode]={'positions':kept,'statistics':expected}
    # Public-identity zero matches must preserve each inherited ranking exactly.
    if not independent_matches(query,nav,False):
        require(case['modes']['title_complete_nav']['messages']==case['modes']['flat_complete_nav']['messages'],'Zero title match changed max-source projection')
    if not independent_matches(query,nav,True):
        require(case['modes']['identity_complete_nav']['messages']==case['modes']['flat_complete_nav']['messages'],'Zero identity match changed max-source projection')
        require(case['modes']['identity_tree_nav']['messages']==case['modes']['tree_nav']['messages'],'Zero identity match changed mean-source projection')
    return results


def verify_rows(output, cases):
    from experiments.concord_migration.transport import canonical
    fixtures={f['id']:f for f in read(output/'fixtures.json')}; rows=read(output/'rows.json')
    stimuli=verify_stimuli(fixtures); selections={key:independent_selection(case) for key,case in cases.items()}
    seen=set(); aggregate=defaultdict(list)
    for row in rows:
        key=(row['case'],row['mode']); require(key not in seen,'Duplicate screen row');seen.add(key)
        fixture=fixtures[row['case']]; blocks={b['id']:b for b in fixture['blocks']}; mode=row['mode'];case=cases[row['case']]
        require(mode in BASE_MODES+NAV_MODES,'Unknown screen mode')
        require(row['factors']==fixture['factors'] and row['budget']==fixture['budget'],'Screen factors/budget differ')
        ids={tuple(p['position']):p['id'] for p in case['block_position_ids']}
        kept={ids[p] for p in selections[row['case']][mode]['positions']}
        require(row['kept_ids']==sorted(kept),'Retained IDs differ from independent selection')
        facts,decisions,identities,_=support_sets(fixture)
        identity_kept={blocks[b]['source'] for b in kept if b.endswith('-header')}
        if mode in NAV_MODES: identity_kept.update(case['navigation']['titles'])
        facts_ok=facts<=kept;decisions_ok=decisions<=kept;identity_ok=identities<=identity_kept
        checks={'fact_coverage':facts_ok,'decision_coverage':decisions_ok,'identity_coverage':identity_ok,
                'all_required':facts_ok and decisions_ok and identity_ok,
                'raw_required_coverage':set(fixture['evaluator']['required_ids'])<=kept,
                'missing_ids':sorted(facts-kept),'missing_decision_ids':sorted(decisions-kept),
                'missing_identity_sources':sorted(identities-identity_kept)}
        for k,v in checks.items(): require(row[k]==v,'Screen semantic coverage mismatch: '+k)
        stats=selections[row['case']][mode]['statistics']
        checks={'prompt_bytes':len(canonical(case['modes'][mode]['messages'])),'body_bytes':stats['old_kept_bytes'],
                'navigation_bytes':stats['navigation_bytes'],'body_budget':stats['body_budget'],'charged_bytes':stats['charged_bytes'],'active':stats['active']}
        for k,v in checks.items():require(row[k]==v,'Screen bytes/activity mismatch: '+k)
        require(mode=='stock' or row['charged_bytes']<=fixture['budget'],'Screen evidence allowance exceeded')
        aggregate[json.dumps([row['factors'],row['budget']],sort_keys=True)].append(row)
    require(seen=={(f,mode) for f in fixtures for mode in BASE_MODES+NAV_MODES},'Incomplete offline factorial rows')
    summary=read(output/'screen-summary.json')
    require(summary['cases']==len(fixtures) and summary['rows']==len(rows),'Screen counts differ')
    groups=[]
    for key,rr in sorted(aggregate.items()):
        factors,budget=json.loads(key);arms={}
        for mode in BASE_MODES+NAV_MODES:
            selected=[r for r in rr if r['mode']==mode]
            arms[mode]={'n':len(selected),'all_required':sum(r['all_required'] for r in selected),
                'facts_complete':sum(r['fact_coverage'] for r in selected),'decisions_complete':sum(r['decision_coverage'] for r in selected),
                'identity_complete':sum(r['identity_coverage'] for r in selected),'mean_prompt_bytes':sum(r['prompt_bytes'] for r in selected)/len(selected)}
        groups.append({'factors':factors,'budget':budget,'arms':arms})
    require(summary['groups']==groups,'Screen aggregate differs from independent recomputation')
    return {'fixtures':len(fixtures),'rows_recomputed':len(rows),'groups_recomputed':len(groups),
            'all_projection_orders_and_messages_reconstructed':True,'stimuli':stimuli,
            'coverage_definition':'Required factual bodies and applicability decision bodies plus necessary source identity; navigation supplies identity only.'}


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
    ('identity_tree_nav', 'stock'), ('identity_tree_nav', 'tree_nav'),
    ('identity_tree_nav', 'title_complete_nav'), ('identity_tree_nav', 'identity_complete_nav'),
    ('tree_nav', 'stock'), ('tree_nav', 'flat_complete_nav'),
    ('tree_nav', 'title_complete_nav'), ('tree_nav', 'identity_complete_nav'),
    ('identity_complete_nav', 'title_complete_nav'), ('title_complete_nav', 'flat_complete_nav'),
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
        repeats[row['repeat']].append(row);cells[row['case']].append(row)
        for key,value in cases[row['case']]['factors'].items():factors[(key,str(value))].append(row)
    relevant=sorted({t['case'] for t in planned});equality=[]
    for case_id in relevant:
        modes=cases[case_id]['modes']
        equality.append({'case':case_id,'contrasts':{
            a+'_vs_'+b:modes[a]['messages']==modes[b]['messages'] for a,b in CONTRASTS}})
    result={'scope':'All frozen domain/structure/reference cells, one live seed and one repeat; controlled constructed tasks, not natural-task generalization.',
        'completed_trial_count':len(rows),'planned_trial_count':len(planned),
        'all_planned_trials_have_metrics':len(rows)==len(planned),
        'overall':{'arms':group_summary(rows),'contrasts':paired(rows)},
        'per_repeat':{str(k):{'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(repeats.items())},
        'per_factor':[{'factor':k[0],'value':k[1],'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(factors.items())],
        'per_cell':[{'case':k,'factors':cases[k]['factors'],'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(cells.items())],
        'initial_projection_equality':equality,
        'cost_note':'All provider input/output count, including common directory, recovery, cached input and failed/capped requests. Constructed prefix has no measured model-generation cost.',
        'attribution_note':'Equal initial inputs with different later actions do not show a policy effect. Source identity priority and max-vs-mean branch aggregation are separate comparisons.'}
    for factor in ('domain','structure','reference'):
        result['per_'+factor]={value:{'arms':group_summary(rr),'contrasts':paired(rr)} for (key,value),rr in sorted(factors.items()) if key==factor}
    return result


def consistency(rows, cases, planned):
    keyed={(r['case'],r['repeat'],r['mode']):r for r in rows};conditions=[]
    repeats=sorted({int(re.search(r'--r([1-9]\d*)--',r['id'])[1]) for r in planned})
    for case_id in sorted({r['case'] for r in planned}):
        contrasts={}
        for candidate,control in CONTRASTS:
            pairs=[]
            for repeat in repeats:
                a=keyed.get((case_id,repeat,candidate));b=keyed.get((case_id,repeat,control))
                if a is None or b is None:continue
                pairs.append({'repeat':repeat,'candidate_correct':a['correct'],'control_correct':b['correct'],
                    'candidate_tokens':a['total_tokens'],'control_tokens':b['total_tokens'],
                    'candidate_reads':a['source_reads'],'control_reads':b['source_reads'],
                    'saving_fraction':(b['total_tokens']-a['total_tokens'])/b['total_tokens']})
            complete=len(pairs)==len(repeats)
            contrasts[candidate+'_vs_'+control]={
                'pairs':pairs,'all_planned_pairs_complete':complete,
                'all_planned_pairs_correct_and_lower_tokens':complete and all(p['candidate_correct'] and p['control_correct'] and p['saving_fraction']>0 for p in pairs),
                'same_initial_model_input':cases[case_id]['modes'][candidate]['messages']==cases[case_id]['modes'][control]['messages']}
        conditions.append({'case':case_id,'factors':cases[case_id]['factors'],'contrasts':contrasts})
    return {'definition':'Descriptive case-level paired directions only. A single planned live repeat cannot measure within-case repeat consistency.',
        'planned_repeats':repeats,'cases':conditions,
        'correct_lower_token_conditions':{a+'_vs_'+b:[c['case'] for c in conditions if c['contrasts'][a+'_vs_'+b]['all_planned_pairs_correct_and_lower_tokens']] for a,b in CONTRASTS},
        'limitations':['One live seed and one repeat per factorial cell do not establish statistical stability.',
                       'All scheduled cells, quality losses, capped failures and regressions remain in results.']}


def verify_schedule(output, protocol, cases):
    fixtures=read(output/'fixtures.json');prepared=read(output/'prepared.json')
    require(len(fixtures)==len({f['id'] for f in fixtures})==len(prepared)==len(cases),'Duplicate or omitted fixture/prepared cases')
    from itertools import product
    expected=set(product(('queue_config','library_rules','venue_booking'),('shared','sparse','paired'),
                         ('exact','alias','descriptive'),range(4),(1200,2400,4800)))
    observed={(f['factors']['domain'],f['factors']['structure'],f['factors']['reference'],f['seed'],f['budget']) for f in fixtures}
    require(len(fixtures)==len(observed) and observed==expected,'Offline factorial cells do not match frozen complete design')
    live={f['id'] for f in fixtures if f['seed']==0 and f['budget']==2400}
    expected_trials={(case+'--r1--'+mode,case,mode) for case in live for mode in BASE_MODES+NAV_MODES}
    trials=protocol['trials'];actual={(t['id'],t['case'],t['mode']) for t in trials}
    require(len(trials)==len(actual) and actual==expected_trials,'Live schedule omitted, repeated or substituted a factorial cell/arm')
    require(protocol['continuation_max_calls']==4 and protocol['max_requests_per_trial']==40
            and protocol['max_requests']==4*len(trials),'Request limits differ from fixed continuation contract')
    return {'offline_cases':len(fixtures),'live_cases':len(live),'planned_live_trials':len(trials),
            'one_repeat_all_arms_and_all_live_factorial_cells':True}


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
    schedule_checks = verify_schedule(output, protocol, cases)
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
         'reads_outside_required_support_sources':sum(p not in support_sets(fixtures[r['case']])[3] for p in r['read_sources']),
         'note':'Evaluator-only diagnostic; a non-support source read may still be used to identify a source. These labels were never exposed online.'}
        for r in complete_rows]
    audit = {'status': 'passed_completed_run' if summary is not None else 'passed_stopped_run',
        'experiment_completed': summary is not None, 'planned_trials': len(planned),
        'trials_with_metrics': len(complete_rows), 'partial_trials': partial_rows,
        'frozen_hashes_verified': counts, 'ledger_totals': totals,
        'navigation_provenance': navigation_checks,
        'offline_screen_recomputation': screen_checks,
        'factorial_schedule': schedule_checks,
        'transport_errors': sum(r['transport_error_records'] for r in error_records),
        'provider_accounting_complete': usage['accounting_complete'],
        'checks': ['Frozen source and fixture hashes', 'Public corpus, exact answer and descriptive applicability validation', 'Independent BM25, identity spans, branch ranking, budget selection and message reconstruction', 'Exact initial and continued model inputs',
                   'Named next_action tool_choice in every exact request; one structured call per response',
                   'Raw provider finish_reason retained; only stop/tool_calls accepted for complete named calls',
                   'Tool contract and complete current source responses', 'Request and response hashes',
                   'Strict answer scoring', 'All provider usage and incomplete trial costs'],
        'model_calls_by_audit': 0,
        'limitations': ['Controlled synthetic continuation, not the native complete Concord agent loop.',
                       'Original seeded reading history has no measured model generation cost.',
                       'One live seed and one repeat per condition do not establish statistical stability or natural-task generalization.',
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
