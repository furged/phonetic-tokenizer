import csv
import random
from pathlib import Path

SOURCE = Path("data/processed/word_vocabulary.csv")
OUTPUT = Path("data/processed/manual_validation_sample.csv")

random.seed(42)

bins = {
    "1": [],
    "2-5": [],
    "6-10": [],
    "11-50": [],
    "51-100": [],
    ">100": [],
}

with SOURCE.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        word = row["word"].strip()
        frequency = int(row["frequency"])

        if frequency == 1:
            band = "1"
        elif frequency <= 5:
            band = "2-5"
        elif frequency <= 10:
            band = "6-10"
        elif frequency <= 50:
            band = "11-50"
        elif frequency <= 100:
            band = "51-100"
        else:
            band = ">100"

        bins[band].append((word, frequency))

sample = []

for band, words in bins.items():
    chosen = random.sample(words, min(30, len(words)))
    sample.extend((word, frequency, band) for word, frequency in chosen)

sample.sort(key=lambda x: (x[2], x[0]))

fields = [
    "word",
    "frequency",
    "frequency_band",
    "word_type",
    "canonical_devanagari",
    "transliteration_correct",
    "phoneme_correct",
    "notes",
]

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for word, frequency, band in sample:
        writer.writerow({
            "word": word,
            "frequency": frequency,
            "frequency_band": band,
            "word_type": "",
            "canonical_devanagari": "",
            "transliteration_correct": "",
            "phoneme_correct": "",
            "notes": "",
        })

print(f"Generated {len(sample)} validation words")
print(f"Output: {OUTPUT}")
print("Frequency bands:", {k: len(v) for k, v in bins.items()})