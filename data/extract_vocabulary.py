import re
import csv
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path("data/processed/train_100k.txt")
OUTPUT = Path("data/processed/word_vocabulary.csv")

word_pattern = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

frequencies = Counter()
examples = defaultdict(list)
original_forms = defaultdict(Counter)

with SOURCE.open(encoding="utf-8") as f:
    for line in f:
        sentence = line.strip()
        if not sentence:
            continue

        for match in word_pattern.finditer(sentence):
            original = match.group()
            word = original.lower()

            frequencies[word] += 1
            original_forms[word][original] += 1

            if len(examples[word]) < 3:
                examples[word].append(sentence)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "word", "frequency", "original_forms", "examples"
    ])

    for word, count in frequencies.most_common():
        forms = "; ".join(
            f"{form} ({n})"
            for form, n in original_forms[word].most_common()
        )

        writer.writerow([
            word,
            count,
            forms,
            " || ".join(examples[word])
        ])

print(f"Unique words: {len(frequencies):,}")
print(f"Total word occurrences: {sum(frequencies.values()):,}")
print(f"Saved: {OUTPUT}")
