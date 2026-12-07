import csv
from collections import defaultdict
from pathlib import Path

VOCAB = Path("data/processed/word_vocabulary.csv")
DICTIONARY = Path("data/raw/spelling_variants_expanded.csv")
OUTPUT = Path("data/processed/spelling_dictionary_corpus_audit.csv")

frequencies = {}
examples = {}

with VOCAB.open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        word = row["word"].lower()
        frequencies[word] = int(row["frequency"])
        examples[word] = row["examples"]

mapping = defaultdict(set)

with DICTIONARY.open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        canonical = row["hindi"].strip()

        for column in ("variant_1", "variant_2", "variant_3", "variant_4"):
            variant = row[column].strip().lower()

            if variant:
                mapping[variant].add(canonical)

matched = []
unmatched = []

for variant, canonicals in sorted(mapping.items()):
    count = frequencies.get(variant, 0)

    record = {
        "variant": variant,
        "canonical_options": " | ".join(sorted(canonicals)),
        "frequency": count,
        "examples": examples.get(variant, "")
    }

    if count:
        matched.append(record)
    else:
        unmatched.append(record)

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "variant", "canonical_options", "frequency", "examples"
        ]
    )
    writer.writeheader()
    writer.writerows(matched + unmatched)

ambiguous = [
    (word, options)
    for word, options in mapping.items()
    if len(options) > 1
]

print(f"Dictionary variants: {len(mapping)}")
print(f"Variants found in corpus: {len(matched)}")
print(f"Variants absent from corpus: {len(unmatched)}")
print(f"Total occurrences covered: {sum(x['frequency'] for x in matched):,}")
print(f"Variants with multiple canonical mappings: {len(ambiguous)}")
print(f"Saved audit: {OUTPUT}")

if ambiguous:
    print("\nAmbiguous dictionary entries:")
    for word, options in ambiguous:
        print(f"{word}: {', '.join(sorted(options))}")
