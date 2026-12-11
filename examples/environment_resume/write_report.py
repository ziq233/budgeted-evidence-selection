import csv
from decimal import Decimal
import json

with open("series.csv", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
with open("plot.svg", encoding="utf-8") as handle:
    svg = handle.read()
summary = {"months": len(rows), "total": str(sum((Decimal(row["amount"]) for row in rows), Decimal(0)))}
with open("summary.json", "w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, sort_keys=True)
with open("report.html", "w", encoding="utf-8") as handle:
    handle.write('<!doctype html><meta charset="utf-8"><title>Monthly report</title>\n')
    handle.write('<p>Total: ' + summary["total"] + '</p>\n' + svg)
print(json.dumps(summary))
