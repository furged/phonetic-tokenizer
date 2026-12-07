
import csv
from pathlib import Path

SOURCE = Path("data/processed/top_200_normalization_review.csv")
OUTPUT = Path("data/processed")

CATEGORIES = {
    "HINDI": "hindi_queue.csv",
    "CONTEXT_DEPENDENT": "context_queue.csv",
}

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("Source CSV is empty.")

required = {"word", "frequency", "provisional_category", "examples"}
missing = required - set(rows[0].keys())

if missing:
    raise ValueError(f"Missing columns: {missing}")

for category, filename in CATEGORIES.items():
    selected = [
        row for row in rows
        if row["provisional_category"].strip().upper() == category
    ]

    path = OUTPUT / filename

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(selected)

    print(f"{filename}: {len(selected)} words")

preserved = sum(
    row["provisional_category"].strip().upper()
    in {"ENGLISH", "ABBREVIATION_OR_NOISE"}
    for row in rows
)

print(f"English/noise tokens preserved: {preserved}")
print("Queue preparation complete.")
