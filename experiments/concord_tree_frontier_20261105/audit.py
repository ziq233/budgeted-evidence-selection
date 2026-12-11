"""Independent audit of partial leaf expansion and controlled task families.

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
NAV_MODES = ('identity_complete_nav', 'tree_nav', 'identity_flat_nav', 'flat_coverage_nav', 'tree_frontier_nav')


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
    from experiments.concord_tree_identity_20261105.audit import verify_stimuli as verify_old_stimuli
    old={k:f for k,f in fixtures.items() if f['schema']=='identity-reference-synthetic-v1'}
    new={k:f for k,f in fixtures.items() if f['schema']=='tree-frontier-synthetic-v1'}
    require(len(old)+len(new)==len(fixtures),'Unknown task schema')
    old_result=verify_old_stimuli(old) if old else {}
    predecessor={f['id']:f for f in read(ROOT/'runs/concord-tree-identity-20261105-v1/fixtures.json')}
    require(all(f==predecessor[k] for k,f in old.items()),'Development fixture changed from frozen predecessor')
    patterns={
        'database_connections':(r'The connection-pool limit is (\d+) in standard mode and (\d+) in accelerated mode',r'The connection timeout is (\d+) seconds','pool_limit','connect_timeout_seconds'),
        'warehouse_packing':(r'The carton limit per batch is (\d+) in standard mode and (\d+) in accelerated mode',r'The staging interval is (\d+) minutes','batch_cartons','staging_minutes'),
        'media_archiving':(r'The object limit per batch is (\d+) in standard mode and (\d+) in accelerated mode',r'The integrity-check interval is (\d+) hours','batch_objects','integrity_hours'),
    }
    corpora={};conditional=0;block_counts=set()
    for f in new.values():
        domain=f['factors']['domain'];task=f['factors']['task_type'];ev=f['evaluator'];key=(domain,f['seed'])
        corpus=(f['blocks'],f['sources'])
        require(key not in corpora or corpora[key]==corpus,'New public corpus depends on query task or budget')
        corpora[key]=corpus;by_source=defaultdict(dict)
        for block in f['blocks']:
            kind=block['id'].rsplit('-',1)[1];require(kind not in by_source[block['source']],'Duplicate block kind')
            by_source[block['source']][kind]=block
        sizes={source:len(parts) for source,parts in by_source.items()}
        require(sorted(sizes.values())==[4,4,8,8,12,12] and ev['source_block_counts']==sizes,'Source-size design differs from public blocks')
        block_counts.update(sizes.values())
        require(all({'header','scope','a','b'}<=set(parts) for parts in by_source.values()),'Missing base source clauses')
        titles,aliases=public_metadata(f['blocks']);words=normalized_words(f['question']);targets=ev['query_target_sources']
        expected_n={'single':1,'conditional':1,'compare':2,'distributed':3}[task]
        require(len(targets)==len(set(targets))==expected_n and set(targets)<=set(by_source),'Invalid task target set')
        pa,pb,ka,kb=patterns[domain];values={};attrs={};thresholds={}
        for source,parts in by_source.items():
            a=re.search(pa,parts['a']['text']);b=re.search(pb,parts['b']['text'])
            require(a is not None and b is not None,'Cannot independently parse public operating values')
            values[source]=(int(a[1]),int(a[2]),int(b[1]))
            scope=parts['scope']['text']
            am=re.search(r'Applicability: ([^;=]+) = ([^;]+); ([^.=]+) = ([^.]+)\.',scope)
            tm=re.search(r'is at least (\d+); otherwise use standard mode',scope)
            require(am is not None and tm is not None,'Cannot parse public applicability/mode rule')
            attrs[source]={am[1].strip():am[2].strip(),am[3].strip():am[4].strip()};thresholds[source]=int(tm[1])
        expected_facts={by_source[targets[0]]['a']['id']}
        if task=='single':expected_facts.add(by_source[targets[0]]['b']['id'])
        if task=='compare':expected_facts.add(by_source[targets[1]]['b']['id'])
        if task=='distributed':expected_facts={by_source[t]['a']['id'] for t in targets}
        facts,decisions,identities,_=support_sets(f)
        require(facts==expected_facts,'Task support omits or adds public numeric inputs')
        if task=='conditional':
            conditional+=1;target=targets[0]
            require(decisions=={by_source[target]['scope']['id']} and not identities,'Conditional task lacks mode/applicability evidence')
            require(not any(has_phrase(words,x) for source in titles for x in [titles[source],*aliases[source]]),'Conditional query leaks an identity phrase')
            constraints=ev['descriptor_constraints'];require(len(constraints)==1 and constraints[0]['source']==target,'Unexpected conditional descriptor labels')
            terms=constraints[0]['attributes'];require(len(terms)==2 and terms==attrs[target],'Descriptor differs from public scope')
            require([source for source,a in attrs.items() if all(a.get(k)==v for k,v in terms.items())]==[target],'Descriptor does not uniquely identify source')
            require(all(sum(a.get(k)==v for a in attrs.values())>1 for k,v in terms.items()),'Single property already uniquely identifies source')
            require(all(has_phrase(words,v) for v in terms.values()),'Question omits declared public attribute')
            load_match=re.search(r'there are (\d+) ',f['question']);require(load_match is not None,'Question lacks observed load')
            load=int(load_match[1]);threshold=thresholds[target];mode='accelerated' if load>=threshold else 'standard'
            require(ev['condition']=={'source':target,'observed_load':load,'public_threshold':threshold,'comparison':'at least','mode':mode},'Evaluator mode differs from public conditional rule')
            answer=ka+'='+str(values[target][1 if mode=='accelerated' else 0])
        else:
            require(not decisions and identities==set(targets) and not ev['descriptor_constraints'] and ev['condition'] is None,'Named task has invalid support labels')
            for target in targets:require(any(has_phrase(words,x) for x in [titles[target],*aliases[target]]),'Question does not identify a required public record')
            if task=='distributed':answer='total_'+ka+'='+str(sum(values[t][0] for t in targets))
            else:answer=ka+'='+str(values[targets[0]][0])+'; '+kb+'='+str(values[targets[-1]][2])
        required=facts|decisions|{by_source[source]['header']['id'] for source in identities}
        require(set(ev['required_ids'])==required,'Raw required set disagrees with semantic task support')
        require(ev['answer']==answer,'Expected answer differs from independently evaluated public data')
    return {'old_development':old_result,'new_public_corpora':len(corpora),'new_answers_recomputed':len(new),
            'conditional_rules_recomputed':conditional,'source_block_counts_verified':sorted(block_counts)}


def verify_navigation(output, cases):
    fixtures = {c['id']: c for c in read(output/'fixtures.json')}
    previous = {c['id']:c for c in read(ROOT/'runs/concord-tree-identity-20261105-v1/prepared.json')}
    require(set(cases) == set(fixtures), 'Prepared inputs must cover every offline fixture')
    checks = []
    for case_id, case in cases.items():
        modes = case['modes']; fixture = fixtures[case_id]
        cohort = 'regression' if fixture['schema']=='identity-reference-synthetic-v1' else 'new_tasks'
        require(case['cohort']==cohort,'Prepared cohort disagrees with fixture schema')
        if cohort=='regression':
            for mode in ('stock','tree_nav','identity_complete_nav'):
                require(modes[mode]['messages']==previous[case_id]['modes'][mode]['messages'] and modes[mode]['sources']==previous[case_id]['modes'][mode]['sources'], 'Legacy baseline input changed')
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


def frontier_scoring(candidates, query, nav, groups):
    matches=independent_matches(query,nav,True);tokens=normalized_words(query)
    positions={i for records in matches.values() for r in records for i in range(*r['query_token_span'])}
    query_terms=sorted({term for i,term in enumerate(tokens) if i not in positions and term not in STOP_WORDS})
    views=[]
    for candidate in candidates:
        body='\n'.join(line for line in candidate['text'].splitlines() if not line.startswith(('Title:','Aliases:')))
        view=' '.join(term for term in normalized_words(body) if term not in STOP_WORDS)
        views.append({**candidate,'text':view})
    scores=independent_scores(views,' '.join(query_terms))
    word_sets=[set(c['text'].split()) for c in views];df=Counter(term for words in word_sets for term in words)
    n=len(candidates);weights={term:math.log(1+(n-df[term]+.5)/(df[term]+.5)) for term in query_terms}
    overlaps=[sorted(words&set(query_terms)) for words in word_sets]
    means={}
    for branch,indices in groups.items():
        top=sorted((scores[k] for k in indices),reverse=True)[:3];means[branch]=sum(top)/len(top)
    maximum=max(means.values(),default=0.0);parents={}
    for branch,indices in groups.items():
        source,version=candidates[indices[0]]['scope']['sources'][0]
        normalized=means[branch]/maximum if maximum>0 else 0.0
        parents[branch]={'branch':branch,'source':source,'version':version,'mean_top3_score':means[branch],
            'normalized_mean':normalized,'tree_factor':1+normalized,'candidate_indices':indices}
    return {'matches':matches,'identity_tokens':sorted({tokens[i] for i in positions}),'query_tokens':query_terms,
            'scores':scores,'weights':weights,'overlaps':overlaps,'parents':parents}


def frontier_order(candidates, scoring, mode, budget):
    unselected=set(range(len(candidates)));selected=[];counts=Counter();trace=[];used=0
    coverage=mode!='identity_flat_nav'
    def value(k):
        c=candidates[k];overlap=scoring['overlaps'][k]
        gain=sum(scoring['weights'][t]/(1+counts[t]) for t in overlap) if coverage else scoring['scores'][k]
        density=gain/c['bytes'];factor=scoring['parents'][c['branch']]['tree_factor'] if mode=='tree_frontier_nav' else 1.0
        score=density*factor if coverage else scoring['scores'][k];source=c['scope']['sources'][0][0]
        matched=source in scoring['matches']
        rank=(not matched,-score,-scoring['scores'][k],-c['position'][0],c['position'][1])
        return gain,density,factor,score,matched,rank
    while unselected:
        affordable=[k for k in unselected if candidates[k]['bytes']<=budget-used]
        if not affordable:
            reason='budget_exhausted' if used==budget else 'remaining_blocks_exceed_budget';break
        eligible=[k for k in affordable if not coverage or value(k)[0]>0]
        if not eligible:reason='no_positive_gain';break
        k=min(eligible,key=lambda x:value(x)[-1]);gain,density,factor,score,matched,_=value(k)
        c=candidates[k];source,version=c['scope']['sources'][0]
        trace.append({'step':len(selected)+1,'candidate_index':k,'position':list(c['position']),
            'branch':c['branch'],'source':source,'version':version,'identity_matched':matched,
            'gain':gain,'density':density,'parent_factor':factor,'rank_score':score,'leaf_bm25':scoring['scores'][k],
            'cost_bytes':c['bytes'],'used_bytes_before':used,'used_bytes_after':used+c['bytes'],
            'remaining_bytes_after':budget-used-c['bytes'],'overlap_terms':scoring['overlaps'][k],
            'term_counts_before':{t:counts[t] for t in scoring['overlaps'][k]}})
        selected.append(k);unselected.remove(k);used+=c['bytes'];counts.update(scoring['overlaps'][k])
    else:reason='all_candidates_selected'
    blocked=[k for k in unselected if candidates[k]['bytes']>budget-used]
    termination={'reason':reason,'remaining_bytes':budget-used,'unselected_blocks':len(unselected),
        'budget_blocked_blocks':len(blocked),'budget_blocked_positive_gain_blocks':sum(value(k)[0]>0 for k in blocked),
        'selected_term_counts':dict(sorted(counts.items()))}
    return selected,trace,termination


def independent_selection(case):
    from experiments.concord_migration.transport import canonical
    from experiments.concord_demand.projection import GUIDE
    stock=case['modes']['stock']['messages'];nav=case['navigation'];newest=nav['inventory_index']
    parts={int(i):entries for i,entries in case['observation_parts'].items()};candidates=[]
    for i,entries in sorted(parts.items()):
        for j,part in enumerate(entries):
            if i==newest or part['scope'] is None or not part['text']:continue
            candidates.append({'position':(i,j),'text':part['text'],'bytes':len(part['text'].encode()),
                'scope':part['scope'],'branch':canonical(part['scope']).decode()})
    query='\n'.join(m['content'] for m in stock if m['role']=='user')
    original_scores=independent_scores(candidates,query);available={c['position'] for c in candidates}
    groups=defaultdict(list)
    for k,c in enumerate(candidates):groups[c['branch']].append(k)
    scoring=frontier_scoring(candidates,query,nav,groups)
    results={}
    for mode in BASE_MODES+NAV_MODES:
        nav_bytes=0 if mode=='stock' else nav['extra_bytes'];body_budget=case['budget']-nav_bytes
        require(body_budget>=0,'Directory exceeds evidence allowance')
        baseline=mode in ('stock','tree_nav','identity_complete_nav')
        matches={};diagnostics=[];order=[];scores=[];trace=[]
        if baseline:
            termination={'reason':'inherited_baseline'}
            config={'policy':'unchanged_inherited_projection','metadata_scoring':'unchanged','partial_expansion':False}
            if mode=='stock':kept=available.copy();used=sum(c['bytes'] for c in candidates)
            else:
                scores=original_scores;tree=mode=='tree_nav'
                if mode=='identity_complete_nav':matches=independent_matches(query,nav,True)
                def rank(k):return (-scores[k],-candidates[k]['position'][0],candidates[k]['position'][1])
                for branch,indices in groups.items():
                    ranked=sorted(indices,key=rank);source,version=candidates[indices[0]]['scope']['sources'][0]
                    top=sorted((scores[k] for k in indices),reverse=True)[:3];mean=sum(top)/len(top)
                    base=(-mean,-max(candidates[k]['position'][0] for k in indices),branch) if tree else rank(ranked[0])
                    diagnostics.append({'branch':branch,'source':source,'version':version,
                        'aggregation':'mean_top3' if tree else 'max_block','identity_matched':source in matches,
                        'max_score':scores[ranked[0]],'mean_top3_score':mean,'rank_key':[source not in matches,*base],
                        'candidate_indices':ranked,'positions':[list(candidates[k]['position']) for k in ranked]})
                diagnostics.sort(key=lambda d:tuple(d['rank_key']));order=[k for d in diagnostics for k in d['candidate_indices']]
                kept=set();used=0
                for k in order:
                    c=candidates[k]
                    if used+c['bytes']<=body_budget:kept.add(c['position']);used+=c['bytes']
        else:
            matches=scoring['matches'];scores=scoring['scores']
            order,trace,termination=frontier_order(candidates,scoring,mode,body_budget)
            kept={candidates[k]['position'] for k in order};used=sum(candidates[k]['bytes'] for k in order)
            diagnostics=[scoring['parents'][branch] for branch in sorted(scoring['parents'])]
            config={'policy':mode,'partial_expansion':True,
                'normalization':'NFKC; casefold; Unicode alphanumeric words; inherited generic stop words',
                'metadata_scoring':'Remove Title/Aliases lines only from scoring view; raw blocks and bytes unchanged',
                'identity_query_mask':'Mask the union of matched query token-span positions, preserving identical words outside those spans',
                'covered_identity_tokens':scoring['identity_tokens'],'query_tokens':scoring['query_tokens'],'query_idf':scoring['weights'],
                'identity_priority':'Matched public Title/Alias source first; every other source remains eligible',
                'leaf_gain':('Static metadata-stripped BM25; zero-score affordable leaves remain eligible' if mode=='identity_flat_nav' else 'sum(query_idf[t] / (1 + global_selected_block_count[t]))'),
                'ranking':('identity priority, descending BM25, original position tie-break' if mode=='identity_flat_nav' else 'identity priority, descending gain/raw_UTF8_bytes * parent_factor, descending BM25, original position tie-break'),
                'parent_factor':('1 + parent top3-mean BM25 / maximum parent top3-mean; all-zero means factor 1' if mode=='tree_frontier_nav' else '1'),
                'parent_coefficient':1,'count_scope':'Global across all selected sources','positive_gain_stop':mode!='identity_flat_nav'}
        omitted=available-kept;messages=copy.deepcopy(stock)
        for i,entries in parts.items():
            hidden=[p for j,p in enumerate(entries) if (i,j) in omitted]
            if hidden:
                sources=sorted({source for p in hidden for source,_ in p['scope']['sources']})
                messages[i]['content']=''.join(p['text'] for j,p in enumerate(entries) if (i,j) not in omitted)+'\n[Not loaded from: '+'; '.join(sources)+']\n'
        if omitted:messages[0]['content']+=GUIDE
        if mode!='stock':messages[newest]['content']=nav['content']
        expected={'method':mode,'navigation':nav,'navigation_bytes':nav_bytes,'body_budget':body_budget,
            'budget_old_evidence_bytes':body_budget,'shared_budget':case['budget'],'charged_bytes':used+nav_bytes,
            'newest_tool_index':newest,'candidate_blocks':len(candidates),'source_branches':len(groups),
            'old_available_bytes':sum(c['bytes'] for c in candidates),'old_kept_bytes':used,
            'kept_positions':[list(x) for x in sorted(kept)],'omitted_positions':[list(x) for x in sorted(omitted)],
            'active':bool(omitted),'identity_matches':matches,'ranking_diagnostics':diagnostics,'scores':scores,'traversal_order':order,
            'stock_bytes':len(canonical(stock)),'projected_bytes':len(canonical(messages)),
            'frontier_trace':trace,'frontier_termination':termination,'scoring_config':config}
        require(case['modes'][mode]['messages']==messages,'Projection differs from independent scoring/selection/rendering')
        stats=case['modes'][mode]['statistics']
        for key,value in expected.items():require(stats[key]==value,'Independent statistic mismatch: '+case['id']+'/'+mode+'/'+key)
        results[mode]={'positions':kept,'statistics':expected}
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
        require(row['factors']==fixture['factors'] and row['budget']==fixture['budget'] and row['cohort']==case['cohort'],'Screen factors/budget/cohort differ')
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
        aggregate[json.dumps([row['cohort'],row['factors'],row['budget']],sort_keys=True)].append(row)
    require(seen=={(f,mode) for f in fixtures for mode in BASE_MODES+NAV_MODES},'Incomplete offline factorial rows')
    summary=read(output/'screen-summary.json')
    require(summary['cases']==len(fixtures) and summary['rows']==len(rows),'Screen counts differ')
    groups=[]
    for key,rr in sorted(aggregate.items()):
        cohort,factors,budget=json.loads(key);arms={}
        for mode in BASE_MODES+NAV_MODES:
            selected=[r for r in rr if r['mode']==mode]
            arms[mode]={'n':len(selected),'all_required':sum(r['all_required'] for r in selected),
                'facts_complete':sum(r['fact_coverage'] for r in selected),'decisions_complete':sum(r['decision_coverage'] for r in selected),
                'identity_complete':sum(r['identity_coverage'] for r in selected),'mean_prompt_bytes':sum(r['prompt_bytes'] for r in selected)/len(selected)}
        groups.append({'cohort':cohort,'factors':factors,'budget':budget,'arms':arms})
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
    ('tree_frontier_nav', 'stock'), ('tree_frontier_nav', 'tree_nav'),
    ('tree_frontier_nav', 'identity_complete_nav'), ('tree_frontier_nav', 'identity_flat_nav'),
    ('tree_frontier_nav', 'flat_coverage_nav'), ('flat_coverage_nav', 'identity_flat_nav'),
    ('identity_flat_nav', 'identity_complete_nav'), ('tree_nav', 'stock'),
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
    result={'scope':'All 24 frozen new domain/task-type/seed instances and three selected prior regression anchors, one live repeat; cohorts reported separately, not natural-task generalization.',
        'completed_trial_count':len(rows),'planned_trial_count':len(planned),
        'all_planned_trials_have_metrics':len(rows)==len(planned),
        'overall':{'arms':group_summary(rows),'contrasts':paired(rows)},
        'per_repeat':{str(k):{'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(repeats.items())},
        'per_factor':[{'factor':k[0],'value':k[1],'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(factors.items())],
        'per_cell':[{'case':k,'factors':cases[k]['factors'],'arms':group_summary(v),'contrasts':paired(v)} for k,v in sorted(cells.items())],
        'initial_projection_equality':equality,
        'cost_note':'All provider input/output count, including common directory, recovery, cached input and failed/capped requests. Constructed prefix has no measured model-generation cost.',
        'attribution_note':'Equal initial inputs with different later actions do not show a policy effect. Parent relevance is isolated by frontier versus flat coverage; comparisons against inherited methods also change leaf expansion and scoring representation.'}
    for factor in ('domain','structure','reference','task_type'):
        result['per_'+factor]={value:{'arms':group_summary(rr),'contrasts':paired(rr)} for (key,value),rr in sorted(factors.items()) if key==factor}
    cohorts=defaultdict(list)
    for row in rows:cohorts[cases[row['case']]['cohort']].append(row)
    result['per_cohort']={key:{'arms':group_summary(rr),'contrasts':paired(rr)} for key,rr in sorted(cohorts.items())}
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
        'limitations':['Two new seeds reuse each domain/task template; one live repeat and selected old regression anchors do not establish statistical stability.',
                       'All scheduled cells, quality losses, capped failures and regressions remain in results.']}


def verify_schedule(output, protocol, cases):
    from itertools import product
    fixtures=read(output/'fixtures.json');prepared=read(output/'prepared.json')
    require(len(fixtures)==len({f['id'] for f in fixtures})==len(prepared)==len(cases),'Duplicate or omitted fixture/prepared cases')
    old=[f for f in fixtures if f['schema']=='identity-reference-synthetic-v1']
    new=[f for f in fixtures if f['schema']=='tree-frontier-synthetic-v1']
    expected_old=set(product(('queue_config','library_rules','venue_booking'),('shared','sparse','paired'),('exact','alias','descriptive'),range(4),(1200,2400,4800)))
    actual_old={(f['factors']['domain'],f['factors']['structure'],f['factors']['reference'],f['seed'],f['budget']) for f in old}
    expected_new=set(product(('database_connections','warehouse_packing','media_archiving'),('compare','conditional','single','distributed'),(0,1),(1200,2400,4800)))
    actual_new={(f['factors']['domain'],f['factors']['task_type'],f['seed'],f['budget']) for f in new}
    require(len(old)==len(actual_old) and actual_old==expected_old and len(new)==len(actual_new) and actual_new==expected_new and len(fixtures)==len(old)+len(new),'Offline cohorts do not match complete frozen designs')
    anchors={'identity-library_rules-paired-descriptive-s00-b2400','identity-library_rules-paired-exact-s00-b2400','identity-queue_config-shared-alias-s00-b2400'}
    live_new={f['id'] for f in new if f['budget']==2400};live=live_new|anchors
    expected_trials={(case+'--r1--'+mode,case,mode) for case in live for mode in BASE_MODES+NAV_MODES}
    trials=protocol['trials'];actual={(t['id'],t['case'],t['mode']) for t in trials}
    require(len(trials)==len(actual) and actual==expected_trials,'Live schedule omitted, repeated or substituted a new task or regression anchor')
    require(protocol['continuation_max_calls']==4 and protocol['max_requests_per_trial']==40 and protocol['max_requests']==4*len(trials),'Request limits differ from fixed continuation contract')
    screen=read(output/'screen-protocol.json');previous=ROOT/'runs/concord-tree-identity-20261105-v1'
    require(sha(previous/'fixtures.json')==screen['old_fixtures_sha256'],'Frozen development fixtures changed')
    previous_protocol=read(previous/'protocol.json')
    require(sha(previous/'prepared.json')==previous_protocol['prepared_sha256'],'Legacy baseline prepared evidence changed')
    require(set(screen['live_new_case_ids'])==live_new and set(screen['live_regression_anchors'])==anchors and set(screen['live_case_ids'])==live,'Screen cohort schedule differs')
    return {'offline_cases':len(fixtures),'old_development_cases':len(old),'new_budget_cases':len(new),
            'live_new_tasks':len(live_new),'live_regression_anchors':len(anchors),'planned_live_trials':len(trials),
            'all_new_domain_task_seed_cells_and_named_regressions_included':True}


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
                       'Two new seeds reuse task templates; one repeat and selected old regression anchors do not establish natural-task generalization.',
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
