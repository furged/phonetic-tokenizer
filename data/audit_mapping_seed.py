import csv
import re
from pathlib import Path
from collections import Counter

SEED = Path("data/processed/hindi_mapping_seed.csv")
CORPUS = Path("data/processed/train_100k.txt")
OUTPUT = Path("data/processed/mapping_audit_report.csv")

pattern = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

with SEED.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    mappings = list(reader)

print("Detected columns:", reader.fieldnames)

counts = Counter()

with CORPUS.open(encoding="utf-8") as f:
    for line in f:
        counts.update(w.lower() for w in pattern.findall(line))

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    fields = ["word", "frequency", "candidate_devanagari", "status", "notes"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for row in mappings:
        row = {k.strip().lower(): v for k, v in row.items() if k}
        writer.writerow({
            "word": row.get("word", "").strip().lower(),
            "frequency": counts[row.get("word", "").strip().lower()],
            "candidate_devanagari": row.get("candidate_devanagari", ""),
            "status": row.get("status", ""),
            "notes": row.get("notes", ""),
        })

print(f"Audited {len(mappings)} mappings")
print(f"Report: {OUTPUT}")