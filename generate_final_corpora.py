
import csv
import re
from pathlib import Path

import epitran

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MAPPING_FILE = RESULTS / "normalization_95pct.csv"

SPLITS = {
    "train": DATA / "split_train_100k.txt",
    "test": DATA / "split_test_100k.txt",
}

# Load completed GPT normalization mappings.
mapping = {}

with open(MAPPING_FILE, encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        word = row["word"].strip().lower()
        devanagari = row["canonical_devanagari"].strip()
        word_type = row["word_type"].strip().upper()

        if word and devanagari and word_type == "HINDI":
            mapping[word] = devanagari

print(f"Loaded {len(mapping)} Hindi mappings.")

# Initialize Epitran.
epi = epitran.Epitran("hin-Deva")

# Match words while preserving punctuation and whitespace.
word_pattern = re.compile(r"\w+", flags=re.UNICODE)
devanagari_pattern = re.compile(r"[\u0900-\u097F]+")


def to_devanagari(text):
    return word_pattern.sub(
        lambda match: mapping.get(match.group().lower(), match.group()),
        text
    )


def to_ipa(text):
    def convert(match):
        word = match.group()
        result = epi.transliterate(word)
        return result if result else word

    return devanagari_pattern.sub(convert, text)


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


for split, source_path in SPLITS.items():
    print(f"\nProcessing {split}...")

    roman_lines = read_lines(source_path)

    devanagari_lines = [
        to_devanagari(line) for line in roman_lines
    ]

    phonetic_lines = [
        to_ipa(line) for line in devanagari_lines
    ]

    dev_path = DATA / f"split_{split}_100k_devanagari_final.txt"
    ipa_path = DATA / f"split_{split}_100k_phonetic_final.txt"

    write_lines(dev_path, devanagari_lines)
    write_lines(ipa_path, phonetic_lines)

    assert len(roman_lines) == len(devanagari_lines) == len(phonetic_lines)

    print(f"  Source lines: {len(roman_lines)}")
    print(f"  Devanagari: {dev_path.name}")
    print(f"  Phonetic:   {ipa_path.name}")

print("\nFinal corpus generation complete.")
