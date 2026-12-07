import csv
from pathlib import Path

vocab_path = Path("data/processed/word_vocabulary.csv")
audit_path = Path("data/processed/spelling_dictionary_corpus_audit.csv")
output_path = Path("data/processed/top_200_uncovered_words.csv")

known = set()

with audit_path.open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        if int(row["frequency"]) > 0:
            known.add(row["variant"].lower())

with vocab_path.open(encoding="utf-8-sig", newline="") as f:
    words = [
        row for row in csv.DictReader(f)
        if row["word"].lower() not in known
    ]

words.sort(key=lambda x: int(x["frequency"]), reverse=True)

with output_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["word", "frequency", "original_forms", "examples"]
    )
    writer.writeheader()
    writer.writerows(words[:200])

print(f"Uncovered unique words: {len(words):,}")
print(f"Uncovered occurrences: {sum(int(x['frequency']) for x in words):,}")
print(f"Saved top 200: {output_path}")
