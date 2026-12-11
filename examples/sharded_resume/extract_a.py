import json
from pathlib import Path

source = Path('part_a.jsonl')
destination = Path('artifacts/a.json')
if destination.exists():
    raise FileExistsError('Existing shard must be reused')
with source.open(encoding='utf-8') as handle:
    rows = [json.loads(line) for line in handle if line.strip()]
errors = [row for row in rows if row['status'] >= 500]
destination.parent.mkdir(parents=True, exist_ok=True)
with destination.open('w', encoding='utf-8') as handle:
    json.dump(errors, handle, ensure_ascii=False, indent=2)
print(json.dumps({'output': str(destination), 'error_rows': len(errors)}))
