"""Answer-independent presentation contract and unchanged primary selectors."""
import copy
import hashlib

from experiments.concord_migration.transport import canonical
from experiments.concord_demand import projection as old
from experiments.concord_tree_native.projection import observation_parts

# Identical literal string for every task and arm. No examples, names, answer
# lengths, aliases, gold-derived instructions or task-specific interpolations.
FORMAT = (
    '\nFinal-answer format: In the answer tool, provide a concise but complete '
    'answer to the question. Retain the names, qualifiers, units, and requested '
    'items needed to make the answer unambiguous. Do not add explanations, '
    'justifications, restatements of the question, or unrelated background. '
    'Determine the answer solely from the tool evidence.'
)
OLD_EVIDENCE_BYTES = old.OLD_EVIDENCE_BYTES
GUIDE = old.GUIDE
CONTROL_MODES = ('stock','flat','tree','recent','tree_protect')


def formatted(messages):
    result = copy.deepcopy(messages)
    if result[0].get('role') != 'system' or not isinstance(result[0].get('content'), str):
        raise ValueError('Expected official initial system prompt')
    if FORMAT in result[0]['content']:
        raise ValueError('Format contract was inserted twice')
    result[0]['content'] += FORMAT
    return result


def project(stock, parts, method, budget=OLD_EVIDENCE_BYTES, changed=()):
    if method in ('stock','flat','tree'):
        return old.project(stock, parts, method, budget)
    if method not in ('recent','tree_protect'):
        raise ValueError('Unknown held-out projection arm')
    candidates, newest = old.candidate_blocks(stock, parts)
    available = {c['position'] for c in candidates}
    changed = set(changed)
    pinned = {c['position'] for c in candidates if c['block_id'] in changed} if method=='tree_protect' else set()
    pinned_bytes = sum(c['bytes'] for c in candidates if c['position'] in pinned)
    eligible = [c for c in candidates if c['position'] not in pinned]
    kept, used, order, scores = set(pinned), 0, [], []
    remaining = max(0, budget-pinned_bytes)
    if method=='recent':
        order = sorted(range(len(eligible)), key=lambda k:(-eligible[k]['position'][0],eligible[k]['position'][1]))
        for k in order:
            c=eligible[k]
            if used+c['bytes']<=remaining:
                kept.add(c['position']);used+=c['bytes']
    else:
        question='\n'.join(m['content'] for m in stock if m.get('role')=='user')
        selected,scores,order=old.choose(eligible,question,'tree',remaining)
        kept.update(selected)
    omitted=available-kept
    result=copy.deepcopy(stock);catalogs={}
    for i,entries in sorted(parts.items()):
        hidden=[x for j,x in enumerate(entries) if (i,j) in omitted]
        if not hidden: continue
        sources=sorted({s for x in hidden for s,_ in x['scope']['sources']})
        catalog='[Not loaded from: '+'; '.join(sources)+']\n';catalogs[i]=catalog
        result[i]['content']=''.join(x['text'] for j,x in enumerate(entries) if (i,j) not in omitted)+'\n'+catalog
    if omitted: result[0]['content']+=GUIDE
    for i,original in enumerate(stock):
        if i not in catalogs and not (i==0 and omitted): assert result[i]==original
        assert {k:v for k,v in result[i].items() if k!='content'}=={k:v for k,v in original.items() if k!='content'}
    stats={'method':method,'active':bool(omitted),'budget_old_evidence_bytes':budget,
        'newest_tool_index':newest,'candidate_blocks':len(candidates),
        'source_branches':len({c['branch'] for c in candidates}),
        'kept_positions':sorted(kept),'omitted_positions':sorted(omitted),
        'old_available_bytes':sum(c['bytes'] for c in candidates),
        'old_kept_bytes':sum(c['bytes'] for c in candidates if c['position'] in kept),
        'catalog_bytes':sum(len(s.encode()) for s in catalogs.values()),
        'guide_bytes':len(GUIDE.encode()) if omitted else 0,
        'stock_bytes':len(canonical(stock)),'projected_bytes':len(canonical(result)),
        'scores':scores,'traversal_order':order,'protected_positions':sorted(pinned),
        'protected_bytes':pinned_bytes,'protected_budget_excess':max(0,pinned_bytes-budget)}
    assert stats['old_kept_bytes']<=max(budget,pinned_bytes)
    return result,stats


class NativeProjection:
    def __init__(self,official,mode,record):
        if mode not in CONTROL_MODES: raise ValueError('Unknown held-out mode')
        self.official,self.mode,self.record=official,mode,record
        self.seen={}

    def __call__(self,messages,**kwargs):
        original=self.official(messages,**kwargs)
        stock=formatted(original)
        parts=observation_parts(stock,kwargs['runtime'],kwargs['tool_evidence'])
        current={x['block_id']:canonical(x['scope']).decode() for entries in parts.values()
                 for x in entries if x['scope'] is not None}
        changed=sorted(k for k,v in current.items() if k in self.seen and self.seen[k]!=v)
        # Keep last-seen versions for temporarily invalid blocks as well, so
        # later valid observations with a new version are recognized as changed.
        self.seen.update(current)
        sent,stats=project(stock,parts,self.mode,changed=changed)
        flat,_=project(stock,parts,'flat');tree,_=project(stock,parts,'tree')
        self.record({'official_messages':original,'stock_messages':stock,'sent_messages':sent,
            'observation_parts':parts,'statistics':stats,'changed_block_ids':changed,
            'flat_tree_same':flat==tree,'format_contract':FORMAT,
            'stock_sha256':hashlib.sha256(canonical(stock)).hexdigest(),
            'sent_sha256':hashlib.sha256(canonical(sent)).hexdigest()})
        return sent
