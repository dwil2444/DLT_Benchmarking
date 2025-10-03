#!/usr/bin/env python3
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from fire import Fire

def plot_forest(
    csv_path: str,
    value_field: str = "entropy",  # <-- can pass "entropy" or "surprisal"
    output_dir: str = "rvsu_out",
    plot_filename: str = None,
    palette: str = "deep",
):
    # Load data
    df = pd.read_csv(csv_path)

    # Expect CSV to have columns: ["metric", "rep", "diff"]
    if "metric" not in df.columns or "diff" not in df.columns:
        raise ValueError("CSV must contain at least 'metric' and 'diff' columns.")

    # Group by metric and compute mean + 95% CI
    summary = (
        df.groupby("metric")["diff"]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95"] = 1.96 * summary["sem"]

    # Sort metrics by effect size for plotting
    summary = summary.sort_values("mean", ascending=True)

    # Plot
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

    ax.axvline(0, ls="--", c="black", lw=1)  # reference line at 0
    ax.set_xlabel(f"Δ(R − U) {value_field.capitalize()} (mean ± 95% CI)")
    ax.set_ylabel("Metric")
    ax.set_title(f"R vs U Effect Sizes by Metric ({value_field})")

    plt.tight_layout()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if plot_filename is None:
        plot_filename = f"rvsu_forest_{value_field}.pdf"

    plot_path = Path(output_dir) / plot_filename
    plt.savefig(plot_path, format="pdf", bbox_inches="tight", transparent=True)
    print(f"Saved forest plot to {plot_path}")


def main(
    csv_path: str,
    value_field: str = "entropy",  # <-- specify "entropy" or "surprisal"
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
