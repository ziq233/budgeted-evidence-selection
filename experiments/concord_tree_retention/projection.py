"""Original tree selection with net-byte activation and explicit revisit retention.

These are normal, predeclared selection decisions, never exception recovery.
Only actual completed read_file results after this policy hid their sources can
create a retention obligation. Gold labels and model prose are never inspected.
"""
import copy
import hashlib
from experiments.concord_demand import projection as old
from experiments.concord_holdout.projection import FORMAT, formatted
from experiments.concord_tree_native.projection import observation_parts
from experiments.concord_migration.transport import canonical

MODES = ('stock', 'flat', 'tree', 'tree_gate', 'tree_retain')
BUDGET = old.OLD_EVIDENCE_BYTES
MIN_NET_BYTES = 512


def render(stock, parts, omitted):
    result = copy.deepcopy(stock)
    for i, entries in sorted(parts.items()):
        hidden = [p for j,p in enumerate(entries) if (i,j) in omitted]
        if hidden:
            sources = sorted({s for p in hidden for s,_ in p['scope']['sources']})
            result[i]['content'] = ''.join(p['text'] for j,p in enumerate(entries)
                if (i,j) not in omitted)+'\n[Not loaded from: '+'; '.join(sources)+']\n'
    if omitted:
        result[0]['content'] += old.GUIDE
    return result


class TreePolicy:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError('Unknown tree retention mode')
        self.mode = mode
        self.hidden_sources = set()
        self.retained_sources = set()
        self.seen_calls = set()

    def step(self, stock, parts):
        if self.mode in ('stock','flat','tree'):
            return old.project(stock,parts,self.mode)
        candidates,newest = old.candidate_blocks(stock,parts)
        calls = {c['id']:c['function']['name'] for m in stock for c in m.get('tool_calls',[])}
        new_retained = set()
        for i,m in enumerate(stock):
            if m['role'] != 'tool':
                continue
            call_id = m['tool_call_id']
            if call_id in self.seen_calls:
                continue
            self.seen_calls.add(call_id)
            if calls.get(call_id) == 'read_file' and self.mode == 'tree_retain':
                sources = {s for part in parts.get(i,[]) if part['scope']
                           for s,_ in part['scope']['sources']}
                new_retained.update(sources & self.hidden_sources)
        self.retained_sources.update(new_retained)
        protected = {c['position'] for c in candidates
                     if any(s in self.retained_sources for s,_ in c['scope']['sources'])}
        protected_bytes = sum(c['bytes'] for c in candidates if c['position'] in protected)
        available = {c['position'] for c in candidates}
        questions = [m.get('content') for m in stock if m['role']=='user']
        if not questions or any(not isinstance(q,str) for q in questions):
            raise ValueError('Expected textual user question')
        eligible = [c for c in candidates if c['position'] not in protected]
        selected,_,_ = old.choose(eligible,'\n'.join(questions),'tree',max(0,BUDGET-protected_bytes))
        proposed_kept = protected | selected
        proposed_omitted = available-proposed_kept
        proposed = render(stock,parts,proposed_omitted)
        stock_bytes = len(canonical(stock)); proposed_bytes = len(canonical(proposed))
        net = stock_bytes-proposed_bytes
        # Activation rule accounts for the complete guide/catalog overhead.
        active = bool(proposed_omitted) and net >= MIN_NET_BYTES
        kept = proposed_kept if active else available
        omitted = available-kept
        result = proposed if active else copy.deepcopy(stock)
        for c in candidates:
            if c['position'] in omitted:
                self.hidden_sources.update(s for s,_ in c['scope']['sources'])
        for i,m in enumerate(stock):
            assert {k:v for k,v in result[i].items() if k!='content'} == {k:v for k,v in m.items() if k!='content'}
            if i==newest or (i!=0 and i not in parts):
                assert result[i]==m
        assert not (protected & omitted)
        stats = {'method':self.mode,'active':active,'candidate_blocks':len(candidates),
            'proposed_active':bool(proposed_omitted),'proposed_net_bytes':net,
            'minimum_net_bytes':MIN_NET_BYTES,'gate_deferred':bool(proposed_omitted) and not active,
            'newly_retained_sources':sorted(new_retained),'retained_sources':sorted(self.retained_sources),
            'previously_hidden_sources':sorted(self.hidden_sources),
            'protected_positions':sorted(protected),'protected_bytes':protected_bytes,
            'protected_budget_excess':max(0,protected_bytes-BUDGET),
            'kept_positions':sorted(kept),'omitted_positions':sorted(omitted),
            'old_available_bytes':sum(c['bytes'] for c in candidates),
            'old_kept_bytes':sum(c['bytes'] for c in candidates if c['position'] in kept),
            'stock_bytes':stock_bytes,'projected_bytes':len(canonical(result))}
        return result,stats


class NativeProjection:
    def __init__(self,official,mode,record):
        if mode not in MODES:
            raise ValueError('Unknown native mode')
        self.official,self.mode,self.record = official,mode,record
        # Independent counterfactual states on the same actual action history.
        # Shadow projections cause no model/tool calls and are not live scores.
        self.policies = {m:TreePolicy(m) for m in MODES}

    def __call__(self,messages,**kwargs):
        original = self.official(messages,**kwargs)
        stock = formatted(original)
        parts = observation_parts(stock,kwargs['runtime'],kwargs['tool_evidence'])
        outputs = {m:self.policies[m].step(stock,parts) for m in MODES}
        sent,stats = outputs[self.mode]
        self.record({'official_messages':original,'stock_messages':stock,'sent_messages':sent,
            'observation_parts':parts,'statistics':stats,'format_contract':FORMAT,
            'tree_gate_same':outputs['tree'][0]==outputs['tree_gate'][0],
            'gate_retain_same':outputs['tree_gate'][0]==outputs['tree_retain'][0],
            'flat_tree_same':outputs['flat'][0]==outputs['tree'][0],
            'shadow_statistics':{m:v[1] for m,v in outputs.items()},
            'stock_sha256':hashlib.sha256(canonical(stock)).hexdigest(),
            'sent_sha256':hashlib.sha256(canonical(sent)).hexdigest()})
        return sent
