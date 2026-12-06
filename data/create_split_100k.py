import random
from pathlib import Path

SEED = 42
TEST_FRAC = 0.1

with open("data/processed/train_100k.txt", encoding="utf-8") as f:
    sentences = [line.strip() for line in f if line.strip()]

indices = list(range(len(sentences)))
random.Random(SEED).shuffle(indices)

n_test = int(len(sentences) * TEST_FRAC)
test_indices = set(indices[:n_test])

train = [s for i, s in enumerate(sentences) if i not in test_indices]
test = [s for i, s in enumerate(sentences) if i in test_indices]

Path("data/processed/split_train_100k.txt").write_text(
    "\n".join(train) + "\n", encoding="utf-8"
)
Path("data/processed/split_test_100k.txt").write_text(
    "\n".join(test) + "\n", encoding="utf-8"
)

print(f"Train: {len(train)}, Test: {len(test)}")