import pandas as pd

p = "data/processed/normalization_validation_180.csv"
df = pd.read_csv(p, dtype=str).fillna("")

df.loc[df.word == "bhyi", "canonical_devanagari"] = "???"
df.loc[df.word == "bhyi", "notes"] = "Nonstandard Roman spelling of ???."

df.loc[df.word == "pasnad", "notes"] = "Nonstandard Roman spelling of ????."

df.to_csv(p, index=False, encoding="utf-8-sig")

df[df.word_type == "HINDI"].to_csv(
    "data/processed/hindi_transliteration_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Updated. Hindi entries:", (df.word_type == "HINDI").sum())
