
import random
import re
from pathlib import Path

WORDS = ["liye", "hain", "mein", "koi", "apne"]
SAMPLE_SIZE = 5
random.seed(42)

pattern = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
samples = {word: [] for word in WORDS}
counts = {word: 0 for word in WORDS}

with Path("data/processed/train_100k.txt").open(encoding="utf-8") as f:
    for line in f:
        found = {m.group().lower() for m in pattern.finditer(line)}

        for word in WORDS:
            if word not in found:
                continue

            counts[word] += 1
            if len(samples[word]) < SAMPLE_SIZE:
                samples[word].append(line.strip())
            else:
                j = random.randrange(counts[word])
                if j < SAMPLE_SIZE:
                    samples[word][j] = line.strip()

for word in WORDS:
    print(f"\n=== {word} | occurrences in matching lines: {counts[word]} ===")
    for sentence in samples[word]:
        print(sentence)
