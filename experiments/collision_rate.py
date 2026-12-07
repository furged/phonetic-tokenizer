import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
"""Collision rate using the saved 100K tokenizers."""

import csv
from pathlib import Path

from tokenizers import Tokenizer
from tokenizer.phonetic_g2p import PhoneticTokenizer

GROUPS_PATH = Path("data/raw/spelling_variants.csv")
BPE_PATH = Path("results/tokenizer_bpe_100k.json")
PHONETIC_PATH = Path("results/tokenizer_phonetic_100k.json")
OUT_PATH = Path("results/tables/collision_rate_100k.csv")


def read_groups(path):
    groups = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = [i for i, name in enumerate(header)
                if name.startswith("variant_")]

        for row in reader:
            variants = [
                row[i].strip() for i in cols
                if i < len(row) and row[i].strip()
            ]
            if len(variants) >= 2:
                groups.append(variants)

    return groups


def collides(encode, variants):
    sequences = [tuple(encode(v)) for v in variants]
    return len(set(sequences)) == 1


def main():
    for path in (GROUPS_PATH, BPE_PATH, PHONETIC_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    groups = read_groups(GROUPS_PATH)
    if not groups:
        raise ValueError("No spelling groups found.")

    # Load the exact saved 100K tokenizers.
    bpe = Tokenizer.from_file(str(BPE_PATH))
    phonetic_bpe = Tokenizer.from_file(str(PHONETIC_PATH))

    # Same eSpeak G2P preprocessing as phonetic training.
    phonetic_g2p = PhoneticTokenizer()

    def encode_bpe(text):
        return bpe.encode(text).ids

    def encode_phonetic(text):
        phonemes = phonetic_g2p.text_to_phonemes(text)
        return phonetic_bpe.encode(" ".join(phonemes)).ids

    total = len(groups)
    bpe_hits = sum(collides(encode_bpe, g) for g in groups)
    phonetic_hits = sum(collides(encode_phonetic, g) for g in groups)

    print(f"Groups: {total}")
    print(f"BPE vocab: {bpe.get_vocab_size()}")
    print(f"Phonetic-BPE vocab: {phonetic_bpe.get_vocab_size()}")
    print(f"BPE: {bpe_hits}/{total} = {bpe_hits / total:.3f}")
    print(f"Phonetic-BPE: {phonetic_hits}/{total} = {phonetic_hits / total:.3f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Tokenizer", "Groups", "Colliding groups", "Collision rate"
        ])
        writer.writerow([
            "BPE", total, bpe_hits, f"{bpe_hits / total:.3f}"
        ])
        writer.writerow([
            "Phonetic-BPE", total, phonetic_hits,
            f"{phonetic_hits / total:.3f}"
        ])

    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
