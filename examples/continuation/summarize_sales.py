"""Produce verifiable JSON and HTML from the persisted cleaned data."""
import csv
from decimal import Decimal
import html
import json

with open("cleaned.csv", newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
monthly = {}
for row in rows:
    month = row["date"][:7]
    monthly[month] = monthly.get(month, Decimal("0")) + Decimal(row["amount"])
summary = {"valid_rows": len(rows), "monthly": {month: str(value) for month, value in sorted(monthly.items())},
           "total": str(sum(monthly.values(), Decimal("0")))}
with open("summary.json", "w", encoding="utf-8") as target:
    json.dump(summary, target, ensure_ascii=False, indent=2)
    target.write("\n")
table = "".join(f"<tr><td>{html.escape(month)}</td><td>{value}</td></tr>" for month, value in summary["monthly"].items())
with open("report.html", "w", encoding="utf-8") as target:
    target.write('<!doctype html><html lang="zh"><meta charset="utf-8"><title>月度销售汇总</title>'
                 '<h1>月度销售汇总</h1><table><tr><th>月份</th><th>金额</th></tr>' + table
                 + '</table><p>合计：' + summary["total"] + '</p></html>\n')
print(json.dumps(summary, ensure_ascii=False))
