import pandas as pd

p = "data/processed/normalization_validation_180.csv"
df = pd.read_csv(p, dtype=str).fillna("")

corrections = {
    "chikh": "चीख",
    "galiya": "गालियाँ",
    "jag": "जाग",
    "bhagti": "भक्ति",
    "goud": "गोद",
    "tay": "तय",
    "shalwar": "सलवार",
    "lge": "लगे",
}

for word, devanagari in corrections.items():
    m = df["word"].str.lower() == word
    df.loc[m, "canonical_devanagari"] = devanagari
    df.loc[m, "transliteration_correct"] = "YES"

# Do not guess these mappings yet.
uncertain = ["gi", "oi", "sabu", "tya", "ay", "bey", "bn"]

for word in uncertain:
    m = df["word"].str.lower() == word
    df.loc[m, "word_type"] = "UNCERTAIN"
    df.loc[m, "canonical_devanagari"] = ""
    df.loc[m, "transliteration_correct"] = "PENDING"

df.to_csv(p, index=False, encoding="utf-8-sig")

df[df["word_type"] == "HINDI"].to_csv(
    "data/processed/hindi_transliteration_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Updated.")
print("Hindi remaining:", (df["word_type"] == "HINDI").sum())
print("Uncertain:", (df["word_type"] == "UNCERTAIN").sum())