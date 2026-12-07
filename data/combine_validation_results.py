import csv
from pathlib import Path

files = [
    Path("data/processed/normalization_llm_test_10.csv"),
    Path("data/processed/normalization_llm_remaining_170.csv"),
]

results = {}

for path in files:
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            results[row["word"].lower()] = row

output = Path("data/processed/normalization_validation_180.csv")

fields = list(next(iter(results.values())).keys())

with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results.values())

print("Unique words:", len(results))
print("Saved:", output)