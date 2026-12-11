"""A deterministic, inspectable task step. Uses only the Python standard library."""
import csv
from decimal import Decimal, InvalidOperation

with open("sales.csv", newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
cleaned = []
for row in rows:
    try:
        quantity, price = Decimal(row["quantity"]), Decimal(row["unit_price"])
    except InvalidOperation:
        continue
    if not quantity.is_finite() or not price.is_finite() or quantity <= 0 or price < 0:
        continue
    cleaned.append({**row, "amount": str((quantity * price).quantize(Decimal("0.01")))})
with open("cleaned.csv", "w", newline="", encoding="utf-8") as target:
    writer = csv.DictWriter(target, fieldnames=["date", "product", "quantity", "unit_price", "amount"])
    writer.writeheader()
    writer.writerows(cleaned)
print(f"cleaned.csv: {len(cleaned)} valid rows; {len(rows) - len(cleaned)} removed")
