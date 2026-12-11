#!/usr/bin/env python3
"""Regenerate clean final comparison plots and four-seed training curves.

Run from the project root:
    python analyze_final_results.py
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "results" / "metrics"
OUT = ROOT / "results" / "final_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    42: "100k_final_epitran",
    17: "100k_seed17",
    23: "100k_seed23",
    101: "100k_seed101",
}
PIPELINES = ("roman", "devanagari", "phonetic")
LABELS = {
    "roman": "Roman BPE",
    "devanagari": "Devanagari BPE",
    "phonetic": "Phonetic BPE",
}
SEED_LABELS = {seed: f"Seed {seed}" for seed in RUNS}
SMOOTHING_WINDOW = 50  # moving average over 50 batches


def load_final_metrics():
    records = []
    missing = []

    for seed, tag in RUNS.items():
        for pipeline in PIPELINES:
            path = METRICS / f"epoch_metrics_{pipeline}_{tag}.csv"
            if not path.exists():
                missing.append(str(path))
                continue

            df = pd.read_csv(path)
            final = df.loc[df["epoch"] == df["epoch"].max()]
            if len(final) != 1:
                raise ValueError(f"Expected one final epoch in {path}")

            row = final.iloc[0]
            records.append({
                "seed": seed,
                "pipeline": pipeline,
                "bits_per_token": float(row["bits_per_token"]),
                "bits_per_original_char": float(row["bits_per_original_char"]),
                "test_tokens_scored": int(row["test_tokens_scored"]),
                "original_roman_test_characters": int(
                    row["original_roman_test_characters"]
                ),
            })

    if missing:
        raise FileNotFoundError("Missing final metrics CSVs:\n" + "\n".join(missing))

    return pd.DataFrame(records).sort_values(["seed", "pipeline"])


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9)


def make_bar_plot(data, metric, ylabel, filename, title):
    order = list(PIPELINES)
    means = [data.loc[data.pipeline == p, metric].mean() for p in order]
    stds = [data.loc[data.pipeline == p, metric].std(ddof=1) for p in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    positions = range(len(order))
    ax.bar(
        positions,
        means,
        width=0.38,
        yerr=stds,
        capsize=3,
        error_kw={"elinewidth": 1, "capthick": 1},
        linewidth=0.7,
        edgecolor="black",
    )

    ax.set_xticks(list(positions))
    ax.set_xticklabels([LABELS[p] for p in order])
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.margins(y=0.12)
    style_axes(ax)

    for x, mean, sd in zip(positions, means, stds):
        ax.annotate(
            f"{mean:.4f}",
            (x, mean),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=400, bbox_inches="tight")
    plt.close(fig)


def make_paired_plot(data):
    wide = data.pivot(
        index="seed", columns="pipeline", values="bits_per_original_char"
    )
    paired = (
        wide["devanagari"] - wide["phonetic"]
    ).rename("devanagari_minus_phonetic_bits_per_original_char").reset_index()
    paired.to_csv(OUT / "paired_phonetic_vs_devanagari.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.axhline(0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
    ax.plot(
        paired["seed"],
        paired["devanagari_minus_phonetic_bits_per_original_char"],
        marker="o",
        markersize=5,
        linewidth=1.5,
    )
    ax.set_xlabel("Random seed", fontsize=10)
    ax.set_ylabel("Devanagari − Phonetic (bits/character)", fontsize=10)
    ax.set_title("Paired seed-wise difference\n(positive values favor phonetic)", fontsize=12)
    ax.set_xticks(sorted(RUNS))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(
        OUT / "paired_difference_phonetic_vs_devanagari.png",
        dpi=400,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_training_plot():
    """Three panels; each panel compares the four seeds for one representation."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    missing = []
    found = 0

    for ax, pipeline in zip(axes, PIPELINES):
        for seed, tag in RUNS.items():
            path = METRICS / f"batch_loss_{pipeline}_{tag}.csv"
            if not path.exists():
                missing.append(str(path))
                continue

            df = pd.read_csv(path)
            required = {"global_step", "loss"}
            if not required.issubset(df.columns):
                raise ValueError(
                    f"{path} must contain columns {sorted(required)}; "
                    f"found {list(df.columns)}"
                )

            df = df.sort_values("global_step")
            # Smooth noisy batch-level loss while preserving the full training trajectory.
            smoothed = df["loss"].rolling(
                window=SMOOTHING_WINDOW, min_periods=1
            ).mean()

            ax.plot(
                df["global_step"],
                smoothed,
                linewidth=1.25,
                label=SEED_LABELS[seed],
            )
            found += 1

        ax.set_title(LABELS[pipeline], fontsize=11, pad=10)
        ax.set_xlabel("Training step", fontsize=9)
        style_axes(ax)

    if missing:
        plt.close(fig)
        raise FileNotFoundError(
            "Missing batch-loss CSVs needed for the four-seed training plot:\n"
            + "\n".join(missing)
        )

    axes[0].set_ylabel("Training loss (smoothed, 50-batch mean)", fontsize=9)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle("Training loss across four random seeds", fontsize=13, y=1.12)
    fig.tight_layout()
    fig.savefig(
        OUT / "training_loss_all_seeds.png",
        dpi=400,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Training curves plotted: {found} traces")


def main():
    data = load_final_metrics()
    data.to_csv(OUT / "per_seed_metrics.csv", index=False)

    summary = (
        data.groupby("pipeline")[["bits_per_token", "bits_per_original_char"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / "summary_mean_std.csv", index=False)

    make_bar_plot(
        data,
        "bits_per_original_char",
        "Bits per original character",
        "bits_per_original_character.png",
        "Bits per original character (mean ± SD)",
    )
    make_bar_plot(
        data,
        "bits_per_token",
        "Bits per token",
        "bits_per_token.png",
        "Bits per token (mean ± SD)",
    )
    make_paired_plot(data)
    make_training_plot()

    print(f"Updated plots and summaries in: {OUT}")
    print("Replaced the three existing PNGs and added training_loss_all_seeds.png.")
    print("\nMean ± sample SD:")
    for _, row in summary.iterrows():
        print(
            f'{row["pipeline"]:12s} '
            f'bits/token {row["bits_per_token_mean"]:.6f} ± '
            f'{row["bits_per_token_std"]:.6f} | '
            f'bits/character {row["bits_per_original_char_mean"]:.6f} ± '
            f'{row["bits_per_original_char_std"]:.6f}'
        )


if __name__ == "__main__":
    main()
