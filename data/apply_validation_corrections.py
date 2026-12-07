import pandas as pd
from pathlib import Path
import shutil

p = Path("data/processed/normalization_validation_180.csv")
backup = p.with_name("normalization_validation_180_backup.csv")
shutil.copy2(p, backup)

df = pd.read_csv(p, dtype=str).fillna("")

mappings = {
    "chikh": "???",
    "galiya": "???????",
    "goud": "???",
    "jag": "???",
    "bhagti": "?????",
    "shalwar": "?????",
    "tay": "??",
}

for word, devanagari in mappings.items():
    mask = df["word"].str.lower() == word
    df.loc[mask, "canonical_devanagari"] = devanagari

categories = {
    "ans": "ABBREVIATION",
    "abang": "OTHER_LANGUAGE",
    "dats": "ENGLISH",
    "ohh": "ENGLISH",
}

for word, category in categories.items():
    mask = df["word"].str.lower() == word
    df.loc[mask, "word_type"] = category
    df.loc[mask, "canonical_devanagari"] = ""

df.to_csv(p, index=False, encoding="utf-8-sig")

hindi = df[df["word_type"] == "HINDI"]
hindi.to_csv(
    "data/processed/hindi_transliteration_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Corrections applied.")
print("Hindi entries remaining:", len(hindi))
print("Backup:", backup)
