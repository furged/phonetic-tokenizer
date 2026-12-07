import csv
import json
import os
from pathlib import Path
from openai import OpenAI

SOURCE = Path("data/processed/manual_validation_with_context.csv")
OUTPUT = Path("data/processed/normalization_llm_test_10.csv")

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set in this PowerShell session.")

with SOURCE.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

rows = sorted(rows, key=lambda r: int(r["frequency"]), reverse=True)[:10]

client = OpenAI()

results = []

for i, row in enumerate(rows, 1):
    prompt = f"""
You are normalizing Romanized Hindi/Hinglish for a linguistic research dataset.

Identify the intended use of the target word from its sentence contexts.

Rules:
- If it is Hindi written in Roman script, provide its canonical Devanagari form.
- If it is English, a name, abbreviation, number, or uncertain, preserve the original word.
- Do not translate.
- Use context to resolve ambiguity.
- Do not guess when context is insufficient.
- Return valid JSON only.

Target word: {row['word']}
Frequency: {row['frequency']}
Sentence contexts:
{row['corpus_examples']}

Return this JSON structure:
{{
  "word_type": "HINDI, ENGLISH, PROPER_NOUN, ABBREVIATION, NUMBER, or UNCERTAIN",
  "canonical_devanagari": "Devanagari form, or original word if not Hindi",
  "confidence": "HIGH, MEDIUM, or LOW",
  "notes": "Brief explanation"
}}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0
    )

    result = json.loads(response.choices[0].message.content)
    results.append({**row, **result})
    print(f"{i}/10 completed: {row['word']}")

fields = list(dict.fromkeys(k for r in results for k in r))

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved: {OUTPUT}")
