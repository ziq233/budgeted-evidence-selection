"""Atomic public-text dependency components under the existing byte budget.

Only text, provenance and query are accepted. Neither fixture IDs nor labels
enter this module. Edges are deliberately conservative lexical hypotheses,
not claims of complete semantic dependency extraction.
"""
from collections import Counter,defaultdict
import re

from experiments.concord_demand.projection import candidate_blocks,STOP_WORDS
from experiments.concord_tree_frontier_20261105.projection import _scoring,project as previous
from experiments.concord_tree_identity_20261105.projection import source_navigation,_render,normalize

MODES=('stock','identity_complete_nav','flat_coverage_nav','tree_frontier_nav','flat_bundle_nav','tree_bundle_nav')
CONDITION=re.compile(r'\b(?:at least|at most|less than|greater than|more than|no fewer than|no more than|if|unless|when|below|above|exceeds?|reaches?)\b|\b\d+\s+\w+\s+or\s+(?:longer|shorter|more|less)\b',re.I)


def body(text):
    return '\n'.join(line for line in text.splitlines() if not line.startswith(('Source:','Title:','Aliases:')))


def public_components(candidates):
    """Link a numeric condition clause to same-source numeric alternatives.

    A condition must contain a number and an explicit comparison/condition
    cue. A value clause must contain at least two numeric occurrences and no
    such cue. A pair needs two shared nonnumeric content words. Connected
    components are indivisible; isolated observations remain single nodes.
    """
    parents=list(range(len(candidates)));views=[body(c['text']) for c in candidates]
    words=[{w for w in normalize(v) if not w.isdecimal() and w not in STOP_WORDS} for v in views]
    numbers=[re.findall(r'\b\d+(?:\.\d+)?\b',v) for v in views]
    cues=[list(CONDITION.finditer(v)) for v in views]
    conditions={i for i in range(len(candidates)) if numbers[i] and cues[i]}
    values={i for i in range(len(candidates)) if len(numbers[i])>=2 and not cues[i]}
    def root(i):
        while parents[i]!=i:i=parents[i]
        return i
    edges=[]
    for i in sorted(conditions):
        for j in sorted(values):
            if candidates[i]['branch']!=candidates[j]['branch']:continue
            shared=sorted(words[i]&words[j])
            if len(shared)<2:continue
            parents[root(j)]=root(i)
            edges.append({'condition_position':list(candidates[i]['position']),
                'value_position':list(candidates[j]['position']),'shared_words':shared,
                'condition_cues':[{'text':m.group(),'span':[m.start(),m.end()]} for m in cues[i]],
                'source':candidates[i]['scope']['sources'][0][0],
                'version':candidates[i]['scope']['sources'][0][1]})
    groups=defaultdict(list)
    for i in range(len(candidates)):groups[root(i)].append(i)
    components=sorted(groups.values(),key=lambda g:min(candidates[i]['position'] for i in g))
    return components,edges


def project(stock,parts,mode,budget=2400):
    if mode not in MODES:raise ValueError('Unknown bundle comparison arm')
    if mode not in ('flat_bundle_nav','tree_bundle_nav'):
        return previous(stock,parts,mode,budget)
    nav=source_navigation(stock,parts); allowance=budget-nav['extra_bytes']
    if allowance<0:raise ValueError('Navigation exceeds budget')
    candidates,newest=candidate_blocks(stock,parts)
    question='\n'.join(m['content'] for m in stock if m['role']=='user')
    scoring=_scoring(candidates,question,nav)
    components,edges=public_components(candidates)
    available=set(range(len(components)));counts=Counter();selected=[];trace=[];used=0
    def features(k):
        indices=components[k];first=candidates[indices[0]]
        if len({candidates[i]['branch'] for i in indices})!=1:raise ValueError('Cross-source component')
        terms=set().union(*(set(scoring['overlaps'][i]) for i in indices))
        cost=sum(candidates[i]['bytes'] for i in indices)
        gain=sum(scoring['weights'][w]/(1+counts[w]) for w in terms)
        factor=scoring['parents'][first['branch']]['tree_factor'] if mode=='tree_bundle_nav' else 1.0
        matched=first['scope']['sources'][0][0] in scoring['matches']
        rank=(not matched,-gain/cost*factor,-max(scoring['scores'][i] for i in indices),
              -max(candidates[i]['position'][0] for i in indices),k)
        return gain,cost,terms,factor,rank
    while available:
        eligible=[k for k in available if features(k)[1]<=allowance-used and features(k)[0]>0]
        if not eligible:break
        k=min(eligible,key=lambda x:features(x)[-1]);gain,cost,terms,factor,_=features(k)
        used+=cost;selected.extend(components[k]);counts.update(terms);available.remove(k)
        trace.append({'component':k,'positions':[list(candidates[i]['position']) for i in components[k]],
            'gain':gain,'cost_bytes':cost,'parent_factor':factor,'used_bytes':used,'query_terms':sorted(terms)})
    sent,stats=_render(stock,parts,candidates,selected,allowance)
    sent[nav['inventory_index']]['content']=nav['content']
    if stats['old_kept_bytes']!=used or used+nav['extra_bytes']>budget:raise AssertionError('Bundle budget mismatch')
    stats.update({'method':mode,'navigation':nav,'navigation_bytes':nav['extra_bytes'],
        'body_budget':allowance,'shared_budget':budget,'charged_bytes':used+nav['extra_bytes'],
        'components':[[list(candidates[i]['position']) for i in group] for group in components],
        'dependency_edges':edges,'bundle_trace':trace,
        'dependency_rule':'same source/version; numeric comparison clause to non-condition multi-number clause; two shared content words; connected components',
        'relation_query_independent':True,'parent_factor_enabled':mode=='tree_bundle_nav'})
    return sent,stats
