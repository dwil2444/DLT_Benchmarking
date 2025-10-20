#!/usr/bin/env python3
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from fire import Fire


def plot_forest(
    csv_path: str,
    value_field: str = "f1",  # options: "f1" or "exact_match"
    output_dir: str = "rvsu_out",
    plot_filename: str = None,
    palette: str = "deep",
):
    """
    Create a forest plot showing Δ(R−U) mean differences across syntactic metrics
    for a given evaluation variable (e.g., F1 or Exact Match).

    Args:
        csv_path (str): Path to the per-repetition diff CSV (e.g., rvsu_diffs_f1.csv).
        value_field (str): Name of the metric being plotted ("f1" or "exact_match").
        output_dir (str): Directory to save the output plot.
        plot_filename (str): Custom name for the plot file (optional).
        palette (str): Seaborn palette.
    """

    df = pd.read_csv(csv_path)

    if not {"metric", "diff"}.issubset(df.columns):
        raise ValueError("CSV must contain at least 'metric' and 'diff' columns.")

    # Summarize by metric
    summary = (
        df.groupby("metric")["diff"]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95"] = 1.96 * summary["sem"]

    # Sort by mean Δ(R−U)
    summary = summary.sort_values("mean", ascending=True)

    # Plot setup
    sns.set(style="whitegrid", palette=palette, context="talk")
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        summary["mean"],
        summary["metric"],
        xerr=summary["ci95"],
        fmt="o",
        color="steelblue",
        ecolor="gray",
        elinewidth=2,
        capsize=4,
    )

    # Reference line at 0
    ax.axvline(0, ls="--", c="black", lw=1)

    # Labels and title
    ax.set_xlabel(f"Δ(R − U) {value_field.upper()} (mean ± 95% CI)")
    ax.set_ylabel("Syntactic Metric")
    ax.set_title(f"R vs U Effect Sizes by Metric ({value_field.upper()})")

    plt.tight_layout()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Default filename
    if plot_filename is None:
        plot_filename = f"rvsu_forest_{value_field}.pdf"

    plot_path = Path(output_dir) / plot_filename
    plt.savefig(plot_path, format="pdf", bbox_inches="tight", transparent=True)
    print(f"Saved forest plot to {plot_path}")


def main(
    csv_path: str,
    value_field: str = "f1",
    output_dir: str = "rvsu_out",
    plot_filename: str = None,
    palette: str = "deep",
):
    plot_forest(
        csv_path=csv_path,
        value_field=value_field,
        output_dir=output_dir,
        plot_filename=plot_filename,
        palette=palette,
    )


if __name__ == "__main__":
    Fire(main)
