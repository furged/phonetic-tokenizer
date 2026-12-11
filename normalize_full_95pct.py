import csv, json, time
from pathlib import Path
from openai import OpenAI

SOURCE = Path("data/processed/normalization_input_95pct.csv")
OUTPUT = Path("results/normalization_95pct.csv")
USAGE = Path("results/normalization_95pct_usage.csv")
MODEL = "gpt-4.1-mini"
BATCH_SIZE = 25

OUTPUT_FIELDS = ["word", "frequency", "original_forms", "example",
                 "word_type", "canonical_devanagari", "confidence", "notes"]
USAGE_FIELDS = ["batch_id", "word_count", "input_tokens",
                "output_tokens", "total_tokens"]

SYSTEM_PROMPT = """
You normalize words for a Hindi/Hinglish linguistic research dataset.
Each item contains a target spelling and up to FIVE distinct corpus contexts
in 'contexts'. Inspect ALL contexts. This is a WORD-LEVEL mapping.

Classify each item as:
HINDI: contexts consistently support Hindi use; return canonical Devanagari.
ENGLISH: contexts consistently support English; preserve exact spelling.
MIXED: contexts demonstrate both Hindi and English uses; preserve exact spelling.
PROPER_NOUN, ABBREVIATION, NUMBER: preserve exact spelling.
UNCERTAIN: evidence is insufficient or ambiguous; preserve exact spelling.

Rules:
- Classify the target token using its local grammar in every context.
- Do not infer language from the dominant language of a sentence.
- Do not label MIXED based only on theoretical ambiguity; contexts must show both uses.
- Do not translate English words or normalize the example sentences.
- Frequency and spelling variants are supporting evidence, never proof.
- MIXED and UNCERTAIN must have LOW confidence and preserve original spelling.
- ENGLISH, PROPER_NOUN, ABBREVIATION, NUMBER must preserve original spelling.
- For HINDI, return the canonical Devanagari form supported by context.
- Interpret common Hinglish shorthand contextually; do not mechanically transliterate.
- Never guess.

Return one result per input item, with no omissions or duplicates.
Each input item has an integer id. Copy that id exactly into its result.
The id is the authoritative identifier; do not rely on reproducing the word.
Return valid JSON:
{"results":[{"id":0,"word_type":"HINDI, ENGLISH, MIXED, PROPER_NOUN, ABBREVIATION, NUMBER, or UNCERTAIN",
"canonical_devanagari":"Devanagari form or exact original word",
"confidence":"HIGH, MEDIUM, or LOW",
"notes":"Brief explanation based on supplied contexts"}]}
"""

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def append_csv(path, fields, rows):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerows(rows)
        f.flush()

def validate(results, batch):
    if not isinstance(results, list):
        raise ValueError("Response missing results list.")
    expected_ids = set(range(len(batch)))
    returned_ids = [x.get("id") for x in results]
    if (len(returned_ids) != len(expected_ids) or
            len(set(returned_ids)) != len(returned_ids) or
            set(returned_ids) != expected_ids):
        raise ValueError(f"Returned ids do not exactly match batch. Expected {sorted(expected_ids)}, got {returned_ids}")
    allowed = {"HINDI", "ENGLISH", "MIXED", "PROPER_NOUN", "ABBREVIATION", "NUMBER", "UNCERTAIN"}
    for x in results:
        word = batch[x["id"]]["word"]
        x["word"] = word
        kind = x.get("word_type")
        if isinstance(kind, str):
            kind = kind.strip().upper()
            x["word_type"] = kind
        if kind not in allowed:
            raise ValueError(f"Invalid type for {word}: {kind}")

        # Be tolerant of harmless formatting differences in model output.
        raw_confidence = x.get("confidence")
        confidence_text = raw_confidence.strip().upper() if isinstance(raw_confidence, str) else ""
        confidence = next((level for level in ("HIGH", "MEDIUM", "LOW")
                           if level in confidence_text), "LOW")
        x["confidence"] = confidence

        mapping = x.get("canonical_devanagari")
        mapping = mapping.strip() if isinstance(mapping, str) else ""

        # Mixed/uncertain and non-Hindi items must retain the source spelling.
        # Repair missing or inconsistent mappings instead of discarding a batch.
        if kind in {"MIXED", "UNCERTAIN", "ENGLISH", "PROPER_NOUN", "ABBREVIATION", "NUMBER"}:
            x["canonical_devanagari"] = word
        else:
            if not mapping:
                raise ValueError(f"HINDI result has no Devanagari mapping for {word}")
            x["canonical_devanagari"] = mapping

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(SOURCE)
    if len(rows) != 12679:
        raise ValueError(f"Expected 12,679 rows; found {len(rows)}")
    required = {"word", "frequency", "original_forms", "example"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    completed = set()
    if OUTPUT.exists():
        completed = {r["word"] for r in read_rows(OUTPUT) if r.get("word")}
    pending = [r for r in rows if r["word"] not in completed]
    batches = [pending[i:i+BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]
    print(f"Total: {len(rows)} | Completed: {len(completed)} | Remaining: {len(pending)} | Batches: {len(batches)}")
    if not pending:
        print("All words already processed.")
        return

    client = OpenAI()
    for number, batch in enumerate(batches, 1):
        payload = [{
            "id": i, "word": r["word"], "frequency": r["frequency"],
            "original_forms": r["original_forms"],
            "contexts": r["example"].split(" || ")
        } for i, r in enumerate(batch)]

        items = None
        last_error = None
        for attempt in range(1, 4):
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0
                )
                u = response.usage
                append_csv(USAGE, USAGE_FIELDS, [{
                    "batch_id": f"{batch[0]['word']}__{batch[-1]['word']}__attempt{attempt}",
                    "word_count": len(batch), "input_tokens": u.prompt_tokens,
                    "output_tokens": u.completion_tokens, "total_tokens": u.total_tokens
                }])
                result = json.loads(response.choices[0].message.content)
                items = result.get("results")
                validate(items, batch)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                print(f"Batch {number}, attempt {attempt}/3 failed: {exc}")
                if attempt < 3:
                    time.sleep(2 ** attempt)

        if last_error is not None:
            raise RuntimeError(
                f"Batch {number} failed after 3 attempts. No results from this batch were saved. "
                f"Its API usage attempts are recorded in {USAGE}. Error: {last_error}"
            ) from last_error

        source_by_word = {r["word"]: r for r in batch}
        output_rows = [{**source_by_word[x["word"]], **x} for x in items]
        append_csv(OUTPUT, OUTPUT_FIELDS, output_rows)
        completed.update(r["word"] for r in batch)
        print(f"Batch {number}/{len(batches)} | {len(batch)} words | "
              f"{u.total_tokens} tokens | progress {len(completed)}/{len(rows)}")

    print(f"Finished. Results: {OUTPUT}")
    print(f"Usage: {USAGE}")

if __name__ == "__main__":
    main()
