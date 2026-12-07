import csv
import re
import random
from pathlib import Path

INPUT = Path("data/processed/manual_validation_sample.csv")
CORPUS = Path("data/processed/train_100k.txt")
OUTPUT = Path("data/processed/manual_validation_with_context.csv")

random.seed(42)

with INPUT.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

words = {r["word"].lower(): [] for r in rows}
counts = {w: 0 for w in words}

pattern = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

with CORPUS.open(encoding="utf-8") as f:
    for line in f:
        found = {m.group().lower() for m in pattern.finditer(line)}

        for word in found.intersection(words):
            counts[word] += 1
            samples = words[word]

            if len(samples) < 3:
                samples.append(line.strip())
            else:
                j = random.randrange(counts[word])
                if j < 3:
                    samples[j] = line.strip()

for row in rows:
    row["corpus_examples"] = " || ".join(words[row["word"].lower()])
    row["corpus_line_count"] = counts[row["word"].lower()]

fields = list(rows[0].keys())

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"Added context for {len(rows)} words")
print(f"Output: {OUTPUT}")