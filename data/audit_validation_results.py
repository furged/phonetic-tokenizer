import pandas as pd

path = "data/processed/normalization_validation_180.csv"
df = pd.read_csv(path)

print("Columns:", df.columns.tolist())
print("\nClassification counts:")
print(df["word_type"].value_counts(dropna=False))

allowed = {
    "HINDI", "ENGLISH", "PROPER_NOUN",
    "ABBREVIATION", "NUMBER", "UNCERTAIN",
    "OTHER_LANGUAGE"
}

invalid = df[~df["word_type"].isin(allowed)]
hindi = df[df["word_type"] == "HINDI"].copy()
uncertain = df[df["word_type"] == "UNCERTAIN"]

invalid.to_csv(
    "data/processed/validation_invalid_labels.csv", index=False
)
hindi.to_csv(
    "data/processed/validation_hindi_review.csv", index=False
)
uncertain.to_csv(
    "data/processed/validation_uncertain_review.csv", index=False
)

print("\nInvalid labels:", len(invalid))
print("Hindi rows to review:", len(hindi))
print("Uncertain rows:", len(uncertain))