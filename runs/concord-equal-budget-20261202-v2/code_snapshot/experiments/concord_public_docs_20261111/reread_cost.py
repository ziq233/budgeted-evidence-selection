"""Budgeted selection from already observed lines, with a literal-search recovery-cost ablation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import log
import re

from . import markdown, pilot, projection_replay


BUDGET = 2400  # UTF-8 bytes in the earlier tool results, including source labels and notice
NOTICE = "[Selected earlier evidence; omitted lines remain available through the tools.]\n"
STOP = set("a an the what which when how where why are is be do does did can should may for of on by in at "
           "to or and as with if it its that this these those from i we my me reply return give only "
           "what's according named using use without would want need also after before".split())
WORD = re.compile(r"[a-z0-9]+", re.I)


def words(text):
    return [word for word in WORD.findall(text.casefold()) if word not in STOP and len(word)>1]


def facets(question):
    content = re.split(r"(?:^|[.!?]\s+)(?:reply|return|answer (?:with|as)|give the answer)\b",
                       question, maxsplit=1, flags=re.I)[0]
    parts = re.split(r"[?;]+|\.\s+|,?\s+and\s+(?=(?:what|which|how|where|can|does|the name|what's)\b)",
                     content, flags=re.I)
    return [part.strip() for part in parts if words(part)] or [question]


def intervals(numbers):
    return [(g[0],g[-1]) for _, group in groupby(enumerate(sorted(numbers)),lambda p:p[1]-p[0])
            if (g := [n for _,n in group])]


def pack(points):
    by_source = defaultdict(list)
    for source, line in points:
        by_source[source].append(line)
    return {source:intervals(lines) for source,lines in sorted(by_source.items())}


def render(keys, lines):
    fragments = []
    for source, ranges in pack(keys).items():
        for start,end in ranges:
            body = "".join(lines[source,n] for n in range(start,end+1))
            fragments.append(f"{source} [lines {start}-{end}]\n{body}")
    return "\n".join(fragments)


@dataclass
class Passage:
    body: tuple
    headings: tuple
    counts: Counter


def passages(lines):
    result = []
    for source, spans in pack(lines).items():
        for begin,end in spans:
            blob = "".join(lines[source,i] for i in range(begin,end+1))
            ancestors = {None:()}
            line = begin
            preceding = ()
            for node in markdown.nodes(source,blob):
                body = node["text"].splitlines(keepends=True)
                parents = ancestors[node["parent"]]
                is_title = markdown.HEADING.match(body[0])
                ancestors[node["id"]] = (*parents,(source,line)) if is_title else parents
                title_words = words(" ".join(lines[k] for k in parents))
                for offset in range(0,len(body),4):
                    content = body[offset:offset+4]
                    keys = tuple((source,line+offset+j) for j,s in enumerate(content) if s.strip())
                    if keys:
                        counts = Counter(words(" ".join(content)))
                        counts.update(title_words)
                        result.append(Passage(keys,parents,counts))
                        if offset==0 and preceding and markdown.FENCE.match(body[0]):
                            combined = preceding + keys
                            if sum(len(lines[k].encode()) for k in combined)<=600:
                                counts = Counter(words(" ".join(lines[k] for k in combined)))
                                counts.update(title_words)
                                result.append(Passage(combined,parents,counts))
                preceding = tuple((source,line+j) for j,s in enumerate(body) if s.strip())[-3:]
                line += len(body)
    return result


def recovery_cost(facet, lines):
    """Optimistic cost of the cheapest literal grep that can return each observed line.

    Penalize long grep results, and price a second lookup for an unreachable line.
    Search only observed lines. The real grep returns at most eight hits and -2/+6 context.
    """
    terms = set(words(facet)) | set(re.findall(r"`([^`]+)`",facet))
    ordered = sorted(lines)
    cheapest = {}
    for term in terms:
        hits = [(source,n) for source,n in ordered if term.casefold() in lines[source,n].casefold()][:8]
        returned = [(source,j) for source,n in hits for j in range(n-2,n+7) if (source,j) in lines]
        size = sum(len(lines[key].encode()) for key in returned)
        estimate = 1 + min(size/BUDGET,1)
        for key in returned:
            cheapest[key] = min(cheapest.get(key,3),estimate)
    return cheapest


def choose(question, old, latest, *, cost_aware):
    candidates = passages(old)
    if not candidates:
        return set()
    df = Counter(term for chunk in candidates for term in chunk.counts)
    idf = {term:log(1+(len(candidates)-n+0.5)/(n+0.5)) for term,n in df.items()}
    avg_len = sum(c.counts.total() for c in candidates)/len(candidates)
    ranked = []
    for facet in facets(question):
        query = set(words(facet))
        costs = recovery_cost(facet,old|latest) if cost_aware else {}
        scores, first_round = [], []
        for i,chunk in enumerate(candidates):
            length = chunk.counts.total()/max(avg_len,1)
            relevance = sum(idf[t]*chunk.counts[t]*2.2/(chunk.counts[t]+1.2*(0.25+0.75*length))
                            for t in sorted(query & chunk.counts.keys()))
            if relevance:
                # A cheap one-lookup passage has factor 1. The two-lookup proxy is capped at 2.
                factor = 1 + (min(costs.get(k,3) for k in chunk.body)-1)/2 if cost_aware else 1
                scores.append((-relevance*factor,i))
                first_round.append((-relevance,i))
        # Always place the strongest topical match for each need before spending the residual budget.
        priority = [min(first_round)[1]] if first_round else []
        ranked.append(iter(priority+[i for _,i in sorted(scores)]))
    selected = set()
    # Each facet gets one eligible passage per round, then fills the same remaining byte budget.
    while True:
        previous = len(selected)
        for ranking in ranked:
            for i in ranking:
                chunk = candidates[i]
                new = (set(chunk.body)|set(chunk.headings))-selected
                if new and len((NOTICE+render(selected|new,old)).encode())<=BUDGET:
                    selected.update(new)
                    break
        if previous==len(selected):
            return selected


class Projection(projection_replay.ContainedProjection):
    def __init__(self, arm, task, revision, workspace):
        if arm not in ("coverage","cost","merged"):
            raise ValueError(arm)
        super().__init__("merged",task,revision,workspace)
        self.method = arm

    def __call__(self, messages, **kwargs):
        sent = super().__call__(messages,**kwargs)
        old, latest, reads = {}, {}, []
        versions = {}
        for i,message in enumerate(sent):
            if message["role"]!="tool":
                continue
            found = {}
            for key in kwargs["tool_evidence"].get(message["tool_call_id"],()):
                block = kwargs["runtime"].get_block(key)
                if not block.is_valid():
                    continue
                ref, = block.source_set
                if versions.setdefault(ref.object_id,ref.version)!=ref.version:
                    raise ValueError("Mixed versions in a frozen-document experiment")
                body = block.content.splitlines(keepends=True)
                if len(body)!=ref.span.end_line-ref.span.start_line+1:
                    raise ValueError("Source span differs from line count")
                for j,line in enumerate(body,ref.span.start_line):
                    where = (ref.object_id,j)
                    if found.setdefault(where,line)!=line:
                        raise ValueError("Inconsistent overlapping source bytes")
            if found:
                old.update(latest)
                latest = found
                reads.append(i)
        record = self.records[-1]
        initial_visible = old.keys()|latest.keys()
        record.update(observed=pack(initial_visible),hidden={},last_observation=
                      pack(latest) if reads and reads[-1]==len(sent)-1 else {}, budget_active=False)
        if len(reads)<2 or self.method=="merged":
            return sent
        prior = reads[:-1]
        older_bytes = sum(len(sent[i]["content"].encode()) for i in prior)
        record["older_output_bytes"] = older_bytes
        if older_bytes<=BUDGET:
            return sent
        old = {k:v for k,v in old.items() if k not in latest}
        question = next(m["content"] for m in messages if m["role"]=="user")
        keep = choose(question,old,latest,cost_aware=self.method=="cost")
        compact = [dict(m) for m in sent]
        for i in prior:
            compact[i]["content"] = ""
        compact[prior[-1]]["content"] = NOTICE+render(keep,old)
        charged = len(compact[prior[-1]]["content"].encode())
        if charged>BUDGET or compact[reads[-1]]!=sent[reads[-1]]:
            raise ValueError("Budget or newest-read invariant failed")
        record.update(budget_active=True,changed_projection=True,hidden=pack(old.keys()-keep),
                      older_output_bytes=charged,charged_bytes=charged,
                      saved_request_bytes=len(pilot.canonical(sent))-len(pilot.canonical(compact)),
                      sent_hash=pilot.digest(pilot.canonical(compact).decode()))
        return compact
