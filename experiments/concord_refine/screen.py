"""Mechanism coverage on already-seen baseline trajectories; zero model calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .projection import MODES, project
from experiments.concord_tree_native.pilot import save


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    roots = ('concord-demand-three-arm-20261023', 'concord-holdout-short-20261023',
             'concord-dynamic-new-20261023')
    rows = []; totals = {mode: Counter() for mode in MODES}
    for name in roots:
        root = Path('runs')/name
        if not root.exists(): raise FileNotFoundError(root)
        for path in sorted((root/'trials').glob('*--stock/projection.jsonl')):
            for index, line in enumerate(path.read_text().splitlines()):
                r = json.loads(line)
                parts = {int(k): v for k, v in r['observation_parts'].items()}
                stock = r['stock_messages']
                outputs = {}
                for mode in MODES:
                    sent, stats = project(stock, parts, mode)
                    outputs[mode] = sent
                    totals[mode].update({'requests': 1, 'active': int(stats['active']),
                        'stock_bytes': stats['stock_bytes'], 'sent_bytes': stats['projected_bytes']})
                rows.append({'source': str(path), 'request': index,
                    'old_flat_tree_same': outputs['flat'] == outputs['tree'],
                    'span_flat_tree_same': outputs['span_flat'] == outputs['span_tree'],
                    'span_vs_old_tree_same': outputs['span_tree'] == outputs['tree']})
    report = {'status': 'offline_only', 'model_calls': 0, 'rows': rows, 'totals': totals,
        'same_history_old_flat_tree_different': sum(not r['old_flat_tree_same'] for r in rows),
        'same_history_span_flat_tree_different': sum(not r['span_flat_tree_same'] for r in rows),
        'interpretation': 'Historical actions fixed; byte differences are not API token savings or live correctness.'}
    save(output/'summary.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
