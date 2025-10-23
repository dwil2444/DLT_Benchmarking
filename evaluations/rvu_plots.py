#!/usr/bin/env python3
"""
Plot forest-style summary of Δ(Random − Hard) performance differences
from the Monte-Carlo Hard-vs-Random analysis.

Each bar shows the mean Δ ± 95% CI for a given syntactic metric
and performance variable (e.g., F1, Precision, Recall).
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from fire import Fire


def plot_hard_vs_random_forest(
    csv_path: str,
    perf_metric: str = "f1",
    output_dir: str = "hard_vs_random_out",
    plot_filename: str = None,
    palette: str = "deep",
):
    """
    Create a forest plot for Δ(Random − Hard) mean differences across complexity metrics.

    Args:
        csv_path (str): Path to 'hard_vs_random_summary.csv'.
        perf_metric (str): Performance metric to plot ("f1", "precision", or "recall").
        output_dir (str): Directory to save the output PDF.
        plot_filename (str): Optional custom name for the saved plot.
        palette (str): Seaborn palette name.
    """
    df = pd.read_csv(csv_path)

    required_cols = {
        "complexity_metric", "perf_metric", "delta_mean", "ci_low", "ci_high"
    }
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain the following columns: {required_cols}")

    # Filter for chosen performance metric
    df = df[df["perf_metric"] == perf_metric].copy()
    if df.empty:
        raise ValueError(f"No rows found for perf_metric='{perf_metric}'")

    # Compute CI width
    df["ci_low_rel"] = df["delta_mean"] - df["ci_low"]
    df["ci_high_rel"] = df["ci_high"] - df["delta_mean"]

    # Sort metrics by effect size
    df = df.sort_values("delta_mean", ascending=True)

    # Significance highlighting
    df["sig"] = df["p_one_sided"] < 0.05

    # Plot setup
    sns.set(style="whitegrid", context="talk", font="serif", palette=palette)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Error bars (Δ ± CI95)
    ax.errorbar(
        df["delta_mean"],
        df["complexity_metric"],
        xerr=[df["ci_low_rel"], df["ci_high_rel"]],
        fmt="o",
        color="steelblue",
        ecolor="gray",
        elinewidth=1.8,
        capsize=4,
        label=None,
    )

    # Highlight significant points
    sig_df = df[df["sig"]]
    ax.scatter(
        sig_df["delta_mean"],
        sig_df["complexity_metric"],
        s=70,
        color="tomato",
        edgecolor="black",
        zorder=3,
        label="p < 0.05",
    )

    # Reference line
    ax.axvline(0, ls="--", c="black", lw=1)

    # Labels
    ax.set_xlabel(r"$\Delta$ (Random − Hard) " + f"{perf_metric.upper()}  (mean ± 95% CI)")
    ax.set_ylabel("Syntactic Metric")
    ax.set_title(f"Sensitivity to Syntactic Complexity ({perf_metric.upper()})", pad=10)

    plt.legend(frameon=False, loc="lower right", fontsize=10)
    plt.tight_layout()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if plot_filename is None:
        plot_filename = f"hard_vs_random_forest_{perf_metric}.pdf"
    plot_path = Path(output_dir) / plot_filename

    plt.savefig(plot_path, format="pdf", bbox_inches="tight", transparent=True)
    print(f"✅ Saved forest plot to {plot_path}")


def main(
    csv_path: str,
    perf_metric: str = "f1",
    output_dir: str = "hard_vs_random_out",
    plot_filename: str = None,
    palette: str = "deep",
):
    plot_hard_vs_random_forest(
        csv_path=csv_path,
        perf_metric=perf_metric,
        output_dir=output_dir,
        plot_filename=plot_filename,
        palette=palette,
    )


if __name__ == "__main__":
    Fire(main)
