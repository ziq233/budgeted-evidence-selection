import argparse
import json
from pathlib import Path
import sqlite3

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="index/events.sqlite3", help="Current path to the existing SQLite index")
args = parser.parse_args()
source = Path(args.db)
if not source.is_file():
    raise FileNotFoundError("Index file does not exist: " + str(source))
with sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True) as database:
    rows = database.execute(
        "SELECT service, COUNT(*), ROUND(AVG(duration_ms), 2) FROM events "
        "WHERE status >= 500 GROUP BY service ORDER BY service"
    ).fetchall()
result = {"total_errors": sum(row[1] for row in rows), "services": [
    {"service": row[0], "errors": row[1], "mean_duration_ms": row[2]} for row in rows
]}
with open("incident_summary.json", "w", encoding="utf-8") as handle:
    json.dump(result, handle, ensure_ascii=False, indent=2)
print(json.dumps({"output": "incident_summary.json", "total_errors": result["total_errors"]}))
