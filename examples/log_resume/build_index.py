import json
from pathlib import Path
import sqlite3

destination = Path("index/events.sqlite3")
if destination.exists():
    raise FileExistsError("Index already exists; do not rebuild it")
with open("requests.jsonl", encoding="utf-8") as handle:
    records = [json.loads(line) for line in handle if line.strip()]
destination.parent.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(destination) as database:
    database.execute("CREATE TABLE events (request_id TEXT PRIMARY KEY, service TEXT, status INTEGER, duration_ms INTEGER)")
    database.executemany("INSERT INTO events VALUES (:request_id, :service, :status, :duration_ms)", records)
print(json.dumps({"database": str(destination), "indexed": len(records)}))
