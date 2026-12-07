import pandas as pd
import json
from pathlib import Path

source = Path("data/processed/normalization_validation_180.csv")
output = Path("data/processed/words_dev.json")

df = pd.read_csv(source, dtype=str).fillna("")
hindi = df[df["word_type"] == "HINDI"]

missing = hindi[hindi["canonical_devanagari"].str.strip() == ""]

if len(missing):
    print("ERROR: Missing mappings:")
    print(missing["word"].to_list())
    raise SystemExit(1)

mapping = dict(zip(
    hindi["word"].str.lower(),
    hindi["canonical_devanagari"].str.strip()
))

output.write_text(
    json.dumps(mapping, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("Dictionary entries:", len(mapping))
print("Saved:", output)