
import csv
from pathlib import Path

source = Path("data/processed/hindi_queue.csv")
output = Path("data/processed/hindi_mapping_template.csv")

with source.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

fields = [
    "word",
    "frequency",
    "original_forms",
    "examples",
    "devanagari_mapping",
    "mapping_type",
    "notes",
]

with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for row in rows:
        writer.writerow({
            "word": row["word"],
            "frequency": row["frequency"],
            "original_forms": row["original_forms"],
            "examples": row["examples"],
            "devanagari_mapping": "",
            "mapping_type": "",
            "notes": "",
        })

print(f"Created {output} with {len(rows)} words.")
