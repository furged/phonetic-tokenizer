
import csv
import re
from pathlib import Path

SOURCE = Path("data/processed/train_100k.txt")
MAPPING = Path("data/processed/hindi_mapping_seed.csv")
OUTPUT = Path("data/processed/train_100k_dev_pilot.txt")
REPORT = Path("data/processed/normalization_pilot_report.csv")

with MAPPING.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

mapping = {
    row["word"].lower(): row["candidate_devanagari"]
    for row in rows
    if row["status"] == "AUTO_CANDIDATE"
    and row["candidate_devanagari"].strip()
}

# Match complete alphabetic tokens, preserving punctuation and spacing.
pattern = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

def normalize_line(line):
    def replace(match):
        word = match.group(0)
        replacement = mapping.get(word.lower())
        return replacement if replacement else word

    return pattern.sub(replace, line)

counts = {word: 0 for word in mapping}
total_replacements = 0

def normalize_and_count(line):
    global total_replacements

    def replace(match):
        global total_replacements
        word = match.group(0)
        replacement = mapping.get(word.lower())

        if replacement:
            counts[word.lower()] += 1
            total_replacements += 1
            return replacement

        return word

    return pattern.sub(replace, line)

with SOURCE.open("r", encoding="utf-8") as f:
    lines = f.readlines()

normalized = [normalize_and_count(line) for line in lines]

OUTPUT.write_text("".join(normalized), encoding="utf-8")

with REPORT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["word", "candidate_devanagari", "replacements"])
    for word, count in counts.items():
        writer.writerow([word, mapping[word], count])

print(f"Input lines: {len(lines)}")
print(f"Mapped words: {len(mapping)}")
print(f"Total replacements: {total_replacements}")
print(f"Output: {OUTPUT}")
print(f"Report: {REPORT}")
print("Original corpus was not modified.")
