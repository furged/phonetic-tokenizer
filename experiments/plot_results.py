import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN_TAG = "100k_epitran_pilot"

RESULTS = Path("results")
LOGS = RESULTS / "logs"
OUTPUT = RESULTS / "plots"
OUTPUT.mkdir(parents=True, exist_ok=True)

NAMES = ["roman", "devanagari", "phonetic"]
LABELS = ["Roman BPE", "Devanagari BPE", "Epitran-IPA BPE"]

# Load BPC results
with open(RESULTS / f"comparison_{RUN_TAG}.json", encoding="utf-8") as f:
    results = json.load(f)

bpc = {
    item["representation"]: item["bpc"]
    for item in results
}

values = [bpc[name] for name in NAMES]
baseline = bpc["roman"]

# 1. BPC comparison
plt.figure(figsize=(9, 5))
bars = plt.bar(LABELS, values)

plt.ylabel("Bits per Character (BPC)")
plt.title("BPC Comparison Across Tokenization Methods")
plt.ylim(0, max(values) * 1.15)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.5f}",
        ha="center",
        va="bottom",
    )

plt.tight_layout()
plt.savefig(OUTPUT / "bpc_comparison.png", dpi=300)
plt.close()


# 2. Training loss curves
plt.figure(figsize=(9, 5))

for name, label in zip(NAMES, LABELS):
    log_path = LOGS / f"train_{name}_{RUN_TAG}.log"

    epochs = []
    losses = []

    with open(log_path, encoding="utf-8") as f:
        for line in f:
            match = re.search(
                r"Epoch\s+(\d+)/\d+.*?Average train loss:\s*([\d.]+)",
                line,
            )
            if match:
                epochs.append(int(match.group(1)))
                losses.append(float(match.group(2)))

    if epochs:
        plt.plot(epochs, losses, marker="o", label=label)

plt.xlabel("Epoch")
plt.ylabel("Training Loss (nats)")
plt.title("Training Loss Across Epochs")
plt.xticks(range(1, 6))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "training_loss.png", dpi=300)
plt.close()


# 3. Relative BPC difference against Roman
relative = [
    ((bpc[name] - baseline) / baseline) * 100
    for name in NAMES
]

plt.figure(figsize=(9, 5))
bars = plt.bar(LABELS, relative)

plt.axhline(0, linewidth=1)
plt.ylabel("BPC Difference vs. Roman (%)")
plt.title("Relative BPC Difference from Roman Baseline")

for bar, value in zip(bars, relative):
    y = bar.get_height()
    offset = 0.15 if y >= 0 else -0.35
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        y + offset,
        f"{value:+.2f}%",
        ha="center",
    )

plt.tight_layout()
plt.savefig(OUTPUT / "relative_bpc.png", dpi=300)
plt.close()


# 4. Corpus token composition
coverage = 17.14
unchanged = 100 - coverage

plt.figure(figsize=(7, 6))
plt.pie(
    [coverage, unchanged],
    labels=["Devanagari-normalized tokens", "Unchanged tokens"],
    autopct="%1.2f%%",
    startangle=90,
)
plt.title("Token Composition of the Normalized Pilot Corpus")
plt.tight_layout()
plt.savefig(OUTPUT / "corpus_composition.png", dpi=300)
plt.close()


print("\nPlots generated:")
for path in sorted(OUTPUT.glob("*.png")):
    print(path)
