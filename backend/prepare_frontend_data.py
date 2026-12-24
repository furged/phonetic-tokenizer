"""Generate verified JSON data files for the frontend directly from repository artifacts.

Run from the repository root:
    python backend/prepare_frontend_data.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"
FINAL_ANALYSIS = RESULTS / "final_analysis"
OUT_DIR = ROOT / "frontend" / "public" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUNS = [
    (42, "100k_final_epitran"),
    (17, "100k_seed17"),
    (23, "100k_seed23"),
    (101, "100k_seed101"),
]
PIPELINES = ("roman", "devanagari", "phonetic")
SMOOTHING_WINDOW = 50


def build_verified_results() -> None:
    # 1. Per-seed metrics from comparison_100k_*.json
    per_seed = []
    experiment_config = None
    for seed, tag in RUNS:
        json_path = RESULTS / f"comparison_{tag}.json"
        items = json.loads(json_path.read_text(encoding="utf-8"))
        for item in items:
            if experiment_config is None:
                experiment_config = {
                    "dataset": "L3Cube-HingCorpus",
                    "sample_lines": 100000,
                    "train_lines": 90000,
                    "test_lines": 10000,
                    "vocab_size": item["vocab_size"],
                    "max_seq_length": item["max_seq_length"],
                    "n_layers": item["n_layers"],
                    "n_heads": item["n_heads"],
                    "n_embed": item["n_embed"],
                    "dropout": item["dropout"],
                    "batch_size": item["batch_size"],
                    "learning_rate": item["learning_rate"],
                    "epochs": item["epochs"],
                    "original_roman_test_characters": item["original_roman_test_characters"],
                    "trainable_parameters": 1338576,
                    "seeds": [42, 17, 23, 101],
                }
            per_seed.append(
                {
                    "seed": item["seed"],
                    "run_tag": item["run_tag"],
                    "pipeline": item["representation"],
                    "bits_per_token": item["bits_per_token"],
                    "bits_per_original_char": item["bits_per_original_char"],
                    "test_tokens_scored": item["test_tokens_scored"],
                    "test_cross_entropy_nats": item["test_cross_entropy_nats"],
                    "original_roman_test_characters": item["original_roman_test_characters"],
                }
            )

    # 2. Aggregate mean & sample SD (ddof=1) computed directly from per_seed
    summary = []
    for p in PIPELINES:
        rows = [r for r in per_seed if r["pipeline"] == p]
        n = len(rows)
        bpt_vals = [r["bits_per_token"] for r in rows]
        bpc_vals = [r["bits_per_original_char"] for r in rows]
        bpt_mean = sum(bpt_vals) / n
        bpc_mean = sum(bpc_vals) / n
        bpt_std = math.sqrt(sum((x - bpt_mean) ** 2 for x in bpt_vals) / (n - 1))
        bpc_std = math.sqrt(sum((x - bpc_mean) ** 2 for x in bpc_vals) / (n - 1))
        summary.append(
            {
                "pipeline": p,
                "bits_per_token_mean": bpt_mean,
                "bits_per_token_std": bpt_std,
                "bits_per_original_char_mean": bpc_mean,
                "bits_per_original_char_std": bpc_std,
                "test_tokens_scored": rows[0]["test_tokens_scored"],
            }
        )

    # 3. Paired difference (devanagari - phonetic bits/original char)
    paired = []
    for seed, tag in RUNS:
        dev = next(r for r in per_seed if r["seed"] == seed and r["pipeline"] == "devanagari")
        pho = next(r for r in per_seed if r["seed"] == seed and r["pipeline"] == "phonetic")
        diff = dev["bits_per_original_char"] - pho["bits_per_original_char"]
        rel_pct = (diff / dev["bits_per_original_char"]) * 100.0
        paired.append(
            {
                "seed": seed,
                "run_tag": tag,
                "devanagari_bpc": dev["bits_per_original_char"],
                "phonetic_bpc": pho["bits_per_original_char"],
                "difference": diff,
                "relative_reduction_pct": rel_pct,
            }
        )

    # 4. Epoch-wise metrics from results/metrics/epoch_metrics_{pipeline}_{tag}.csv
    epoch_metrics = []
    for seed, tag in RUNS:
        for p in PIPELINES:
            ep_path = METRICS / f"epoch_metrics_{p}_{tag}.csv"
            with open(ep_path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    epoch_metrics.append(
                        {
                            "seed": seed,
                            "run_tag": tag,
                            "pipeline": p,
                            "epoch": int(row["epoch"]),
                            "train_loss": float(row["train_loss"]),
                            "bits_per_token": float(row["bits_per_token"]) if row["bits_per_token"] else None,
                            "bits_per_original_char": float(row["bits_per_original_char"]) if row["bits_per_original_char"] else None,
                        }
                    )

    # 5. Smoothed training loss curves (50-batch moving average matching analyze_final_results.py)
    # Sampled every 50 steps (plus first and last step) for crisp, fast frontend rendering.
    training_curves: dict[str, dict[str, list[dict[str, float]]]] = {}
    for seed, tag in RUNS:
        seed_key = str(seed)
        training_curves[seed_key] = {}
        for p in PIPELINES:
            bl_path = METRICS / f"batch_loss_{p}_{tag}.csv"
            steps_losses: list[tuple[int, float]] = []
            with open(bl_path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    steps_losses.append((int(row["global_step"]), float(row["loss"])))
            steps_losses.sort(key=lambda x: x[0])

            window: list[float] = []
            running_sum = 0.0
            sampled: list[dict[str, float]] = []
            total_pts = len(steps_losses)
            for idx, (step, loss) in enumerate(steps_losses):
                window.append(loss)
                running_sum += loss
                if len(window) > SMOOTHING_WINDOW:
                    running_sum -= window.pop(0)
                smoothed = running_sum / len(window)
                if idx == 0 or idx == total_pts - 1 or step % 50 == 0:
                    sampled.append({"step": step, "loss": round(smoothed, 5)})
            training_curves[seed_key][p] = sampled

    payload = {
        "experiment_config": experiment_config,
        "summary": summary,
        "per_seed": per_seed,
        "paired": paired,
        "epoch_metrics": epoch_metrics,
        "training_curves": training_curves,
    }
    out_path = OUT_DIR / "verified_results.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


def build_normalization_data() -> None:
    norm_path = RESULTS / "normalization_95pct.csv"
    rows = []
    type_counts: Counter[str] = Counter()
    conf_counts: Counter[str] = Counter()
    type_occ: Counter[str] = Counter()

    with open(norm_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            word = row["word"].strip()
            freq = int(row["frequency"])
            word_type = row["word_type"].strip().upper()
            dev = row["canonical_devanagari"].strip()
            conf = row["confidence"].strip().upper()
            notes = row["notes"].strip()
            transformed = bool(word_type == "HINDI" and dev)

            type_counts[word_type] += 1
            conf_counts[conf] += 1
            type_occ[word_type] += freq

            rows.append(
                {
                    "w": word,
                    "f": freq,
                    "of": row["original_forms"].strip(),
                    "t": word_type,
                    "d": dev,
                    "c": conf,
                    "n": notes,
                    "m": transformed,
                }
            )

    total_selected_occ = sum(type_occ.values())
    hindi_mapped_occ = type_occ.get("HINDI", 0)

    payload = {
        "stats": {
            "corpus_unique_word_types": 56170,
            "selected_word_types": len(rows),
            "hindi_mapped_types": type_counts.get("HINDI", 0),
            "selected_total_occurrences": total_selected_occ,
            "hindi_mapped_occurrences": hindi_mapped_occ,
            "hindi_occurrence_share_of_selected_pct": round(
                (hindi_mapped_occ / total_selected_occ) * 100.0, 2
            ),
            "category_type_counts": dict(type_counts.most_common()),
            "category_occurrence_counts": dict(type_occ.most_common()),
            "confidence_counts": dict(conf_counts.most_common()),
        },
        "rows": rows,
    }
    out_path = OUT_DIR / "normalization_data.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_verified_results()
    build_normalization_data()
