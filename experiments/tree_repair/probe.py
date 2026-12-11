"""Local index mechanisms only; no LLM savings inferred from local counters."""
import statistics
import time
from .core import Interval, SourceTree


def run():
    rows = []
    for source_count, per_source in [(1, 1024), (1, 16384), (256, 256)]:
        entries = {f's{p}': [Interval(f'{p}:{i}', i*8, i*8+8) for i in range(per_source)]
                   for p in range(source_count)}
        start = time.perf_counter(); index = SourceTree(entries)
        build_seconds = time.perf_counter() - start
        for label, lo, hi, shift in [('sparse', per_source//2*8, per_source//2*8+1, False),
                                      ('dense', 0, per_source*8, False),
                                      ('insertion', per_source//2*8, per_source//2*8, True)]:
            values = {}
            for method in ['flat', 'tree']:
                times = []
                for repeat in range(9):
                    begin = time.perf_counter()
                    result, count = index.query('s0', lo, hi, method, shift)
                    times.append(time.perf_counter()-begin)
                values[method] = {'node_or_interval_visits': count,
                                  'median_seconds': statistics.median(times), 'affected': result}
            assert values['flat']['affected'] == values['tree']['affected']
            row = {'sources': source_count, 'observations_per_source': per_source,
                   'scenario': label, 'affected_count': len(values['flat']['affected']),
                   'tree_build_seconds': build_seconds, 'tree_build_nodes': index.build_nodes,
                   'same_affected_ids': True}
            for method in values:
                row[method] = {k: v for k, v in values[method].items() if k != 'affected'}
            rows.append(row)
    return rows
