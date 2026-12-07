import json
import subprocess
from pathlib import Path

mapping = json.loads(
    Path("data/processed/words_dev.json").read_text(encoding="utf-8")
)

for roman, devanagari in mapping.items():
    result = subprocess.run(
        ["espeak-ng", "-q", "--ipa=3", "-v", "hi", devanagari],
        capture_output=True,
        text=True
    )

    print(f"{roman:15} {devanagari:15} {result.stdout.strip()}")