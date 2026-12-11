import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--left', default='artifacts/a.json')
parser.add_argument('--right', default='artifacts/b.json')
args = parser.parse_args()
left = Path(args.left)
right = Path(args.right)
with left.open(encoding='utf-8') as handle:
    rows_a = json.load(handle)
with right.open(encoding='utf-8') as handle:
    rows_b = json.load(handle)
rows = rows_a + rows_b
groups = {name: [Decimal(row['duration_ms']) for row in rows if row['service'] == name]
          for name in sorted({row['service'] for row in rows})}
result = {'total_errors': len(rows), 'services': [
    {'service': name, 'errors': len(values),
     'mean_duration_ms': float((sum(values) / len(values)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))}
    for name, values in groups.items()]}
with open('incident_summary.json', 'w', encoding='utf-8') as handle:
    json.dump(result, handle, ensure_ascii=False, indent=2)
print(json.dumps({'output': 'incident_summary.json', 'total_errors': result['total_errors']}))
