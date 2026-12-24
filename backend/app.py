"""Minimal FastAPI backend for the Phonetic Tokenizer research playground.

Reuses the exact Devanagari normalization and Epitran (hin-Deva) IPA
conversion logic from `generate_final_corpora.py`, and loads trained
Hugging Face BPE tokenizers from `results/tokenizers/` if present.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import epitran
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from tokenizers import Tokenizer
except ImportError:  # pragma: no cover
    Tokenizer = None

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MAPPING_FILE = RESULTS / "normalization_95pct.csv"
TOKENIZER_DIR = RESULTS / "tokenizers"
RUN_TAG = "100k_final_epitran"

PIPELINES = ("roman", "devanagari", "phonetic")

WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]+")

# Load normalization inventory and Hindi->Devanagari mappings
HINDI_MAPPING: dict[str, str] = {}
INVENTORY_META: dict[str, dict[str, str]] = {}

if not MAPPING_FILE.exists():
    raise FileNotFoundError(f"Normalization file not found: {MAPPING_FILE}")

with open(MAPPING_FILE, encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        word = row["word"].strip().lower()
        devanagari = row["canonical_devanagari"].strip()
        word_type = row["word_type"].strip().upper()
        confidence = row["confidence"].strip().upper()
        if not word:
            continue
        INVENTORY_META[word] = {
            "word_type": word_type,
            "canonical_devanagari": devanagari,
            "confidence": confidence,
        }
        if devanagari and word_type == "HINDI":
            HINDI_MAPPING[word] = devanagari

# Initialize Epitran hin-Deva (matching generate_final_corpora.py)
EPI = epitran.Epitran("hin-Deva")

# Load trained BPE tokenizers if available on disk
LOADED_TOKENIZERS: dict[str, Any] = {}
MISSING_TOKENIZERS: dict[str, str] = {}

for pipeline in PIPELINES:
    tok_path = TOKENIZER_DIR / f"tokenizer_{pipeline}_{RUN_TAG}.json"
    if tok_path.exists() and Tokenizer is not None:
        raw_tok = Tokenizer.from_file(str(tok_path))
        LOADED_TOKENIZERS[pipeline] = (
            raw_tok.compile()
            if hasattr(raw_tok, "compile") and not hasattr(raw_tok, "encode")
            else raw_tok
        )
    else:
        MISSING_TOKENIZERS[pipeline] = str(tok_path.relative_to(ROOT))


def to_devanagari(text: str) -> str:
    return WORD_PATTERN.sub(
        lambda m: HINDI_MAPPING.get(m.group().lower(), m.group()),
        text,
    )


def to_ipa(text: str) -> str:
    def convert(match: re.Match[str]) -> str:
        word = match.group()
        result = EPI.transliterate(word)
        return result if result else word

    return DEVANAGARI_PATTERN.sub(convert, text)


def analyze_words(text: str) -> list[dict[str, Any]]:
    """Return word-by-word transformation details for the input text."""
    items: list[dict[str, Any]] = []
    for match in WORD_PATTERN.finditer(text):
        token = match.group()
        lower = token.lower()
        meta = INVENTORY_META.get(lower)
        has_devanagari = bool(DEVANAGARI_PATTERN.search(token))

        if lower in HINDI_MAPPING:
            dev = HINDI_MAPPING[lower]
            ipa = to_ipa(dev)
            status = "mapped_hindi"
            category = "HINDI"
        elif has_devanagari:
            dev = token
            ipa = to_ipa(token)
            status = "direct_devanagari"
            category = "DEVANAGARI_INPUT"
        else:
            dev = token
            ipa = token
            status = "unchanged"
            category = meta["word_type"] if meta else "OUT_OF_INVENTORY"

        items.append(
            {
                "original": token,
                "devanagari": dev,
                "ipa": ipa,
                "status": status,
                "category": category,
                "confidence": meta["confidence"] if meta else None,
            }
        )
    return items


def run_pipeline(text: str, pipeline: str) -> dict[str, Any]:
    if pipeline not in PIPELINES:
        raise HTTPException(status_code=400, detail=f"Unknown pipeline: {pipeline}")

    devanagari_text = to_devanagari(text) if pipeline in ("devanagari", "phonetic") else None
    ipa_text = to_ipa(devanagari_text) if pipeline == "phonetic" and devanagari_text is not None else None

    if pipeline == "roman":
        represented_text = text
    elif pipeline == "devanagari":
        represented_text = devanagari_text or text
    else:
        represented_text = ipa_text or text

    tok = LOADED_TOKENIZERS.get(pipeline)
    if tok is not None:
        encoding = tok.encode(represented_text)
        ids = list(encoding.ids)
        tokens = (
            list(encoding.tokens)
            if hasattr(encoding, "tokens")
            else [tok.id_to_token(i) or "" for i in ids]
        )
        bpe_available = True
        bpe_missing_reason = None
        vocab_size = tok.get_vocab_size()
    else:
        tokens = None
        ids = None
        bpe_available = False
        bpe_missing_reason = (
            f"Trained BPE artifact not found at `{MISSING_TOKENIZERS[pipeline]}`. "
            "Trained tokenizer JSONs under `results/tokenizers/` are gitignored in this repository."
        )
        vocab_size = None

    return {
        "pipeline": pipeline,
        "original_text": text,
        "devanagari_text": devanagari_text,
        "ipa_text": ipa_text,
        "represented_text": represented_text,
        "original_char_count": len(text),
        "represented_char_count": len(represented_text),
        "bpe_available": bpe_available,
        "bpe_missing_reason": bpe_missing_reason,
        "tokens": tokens,
        "token_ids": ids,
        "token_count": len(tokens) if tokens is not None else None,
        "vocab_size": vocab_size,
        "chars_per_token": (
            round(len(text) / len(tokens), 3) if tokens and len(tokens) > 0 else None
        ),
    }


app = FastAPI(
    title="Sound Over Spelling — Tokenizer Backend",
    version="1.0.0",
    description="Live Devanagari normalization, Epitran hin-Deva IPA conversion, and BPE inference when trained tokenizer artifacts are present.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TokenizeRequest(BaseModel):
    text: str = Field(..., max_length=2000)
    pipeline: str = Field(default="phonetic")
    compare_all: bool = Field(default=False)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "hindi_mappings_loaded": len(HINDI_MAPPING),
        "inventory_entries_loaded": len(INVENTORY_META),
        "epitran_lang": "hin-Deva",
        "bpe_tokenizers_loaded": {p: (p in LOADED_TOKENIZERS) for p in PIPELINES},
        "missing_tokenizer_paths": MISSING_TOKENIZERS,
    }


@app.post("/api/tokenize")
def tokenize(req: TokenizeRequest) -> dict[str, Any]:
    word_breakdown = analyze_words(req.text)
    if req.compare_all:
        results = {p: run_pipeline(req.text, p) for p in PIPELINES}
        return {
            "mode": "compare_all",
            "word_breakdown": word_breakdown,
            "results": results,
        }
    return {
        "mode": "single",
        "word_breakdown": word_breakdown,
        "result": run_pipeline(req.text, req.pipeline),
    }


@app.get("/api/vocab-lookup")
def vocab_lookup(
    pipeline: str = Query(..., pattern="^(roman|devanagari|phonetic)$"),
    query: str = Query(..., min_length=1, max_length=64),
) -> dict[str, Any]:
    tok = LOADED_TOKENIZERS.get(pipeline)
    if tok is None:
        raise HTTPException(
            status_code=404,
            detail=f"Trained BPE tokenizer for '{pipeline}' is not present on disk.",
        )
    vocab = tok.get_vocab()
    matches = [
        {"token": k, "id": v}
        for k, v in sorted(vocab.items(), key=lambda kv: kv[1])
        if query in k
    ][:50]
    return {"pipeline": pipeline, "query": query, "matches": matches}


FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if (
            full_path
            and candidate.is_file()
            and candidate.is_relative_to(FRONTEND_DIST.resolve())
        ):
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
