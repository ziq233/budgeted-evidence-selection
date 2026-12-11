"""Independent randomized follow-up to avoid the midpoint best-case query.

No API calls. Known pre-edit change coordinates, already built indexes. Source
reading, change detection, relocation and persistence are outside this probe.
"""
import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import random
import statistics
import time

from experiments.tree_repair.core import Interval, SourceTree


def describe(values):
    ordered = sorted(values)
    return {'min': ordered[0], 'median': statistics.median(ordered),
            'p95': ordered[int((len(ordered)-1)*.95)], 'max': ordered[-1]}


def run():
    rng = random.Random(2026102307)
    results = []
    for n in [1024, 16384]:
        for overlap in [False, True]:
            rows = [Interval(str(i), i*8, i*8+(rng.randrange(8, 2048) if overlap else 8)) for i in range(n)]
            before = time.perf_counter(); index = SourceTree({'source': rows})
            build = time.perf_counter()-before
            counters = {'flat': [], 'tree': []}
            times = {'flat': [], 'tree': []}
            if not overlap:
                times['sorted_disjoint_bisect'] = []
            starts = [r.start for r in rows]; ends = [r.end for r in rows]
            affected = []
            for _ in range(200):
                start = rng.randrange(n*8)
                end = start+1
                expected = None
                # Alternating order reduces consistently rewarding the second loop.
                methods = ['tree', 'flat'] if _ % 2 else ['flat', 'tree']
                for method in methods:
                    begin = time.perf_counter(); ids, visits = index.query('source', start, end, method)
                    times[method].append(time.perf_counter()-begin); counters[method].append(visits)
                    if expected is None: expected = ids
                    else: assert ids == expected
                if not overlap:
                    begin = time.perf_counter()
                    low, high = bisect_right(ends, start), bisect_left(starts, end)
                    ids = sorted(r.id for r in rows[low:high])
                    times['sorted_disjoint_bisect'].append(time.perf_counter()-begin)
                    assert ids == expected
                affected.append(len(expected))
            results.append({'observations': n, 'overlapping': overlap, 'queries': 200,
                'tree_build_seconds': build, 'tree_build_nodes': index.build_nodes,
                'affected_distribution': describe(affected),
                'visit_distributions': {m: describe(v) for m, v in counters.items()},
                'seconds_distributions': {m: describe(v) for m, v in times.items()},
                'exact_affected_ids_equal': True})
    return {'status': 'completed', 'seed': 2026102307, 'results': results,
            'limitations': ['Local Python microbenchmark, not end-to-end speed or LLM token savings.',
                'An interval tree requires known source and edit coordinates; reading/diffing source is not avoided.',
                'Sorted disjoint ranges admit a simpler binary-search index; not all interval workloads require a tree.',
                'Current live pilot rebuilds its small index per update; large-scale amortized performance is not implemented.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); result = run()
    with args.output.open('x') as handle: json.dump(result, handle, indent=2)
    print(json.dumps(result))
