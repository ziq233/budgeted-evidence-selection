import csv
import matplotlib.pyplot as plt

with open("series.csv", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
figure, axes = plt.subplots(figsize=(5, 3))
axes.bar([row["month"] for row in rows], [float(row["amount"]) for row in rows])
axes.set_ylabel("Amount")
figure.tight_layout()
with open("plot.svg", "w", encoding="utf-8") as handle:
    figure.savefig(handle, format="svg")
plt.close(figure)
print("plot.svg created")
