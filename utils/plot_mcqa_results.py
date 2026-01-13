#!/usr/bin/env python3
"""
Plot MCQA Hard-vs-Random Summary (Seaborn Box Plot Version)

Creates a boxplot-like representation for Δ accuracy, colored by significance.
PDF is vectorized with transparent background.

NOTE:
This script uses mean +/- std to emulate box widths where full bootstrap
samples are not available. If full bootstrap distributions are supplied
instead, we can upgrade this to a true seaborn.boxplot().

Update (DLT → LACE renaming):
- By default, this script *only* renames labels in the plot (and dist_df),
  leaving the CSV + stats untouched.
- Toggle with --use_lace_names=True/False
"""

import pandas as pd
from pathlib import Path
from fire import Fire
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from utils.logger import CustomLogger
logger = CustomLogger(__name__)

# -------------------------
# Display-name mapping (plot labels only)
# -------------------------
DISPLAY_NAME_MAP = {
    "dlt_core": "lace_core",
    "dlt_full": "lace_full",
}


def extract_model_name(csv_path: Path) -> str:
    stem = csv_path.stem
    if stem.endswith("_hard_vs_random_summary"):
        return stem.replace("_hard_vs_random_summary", "")
    return stem


def detect_p_column(df: pd.DataFrame) -> str:
    """Robust auto-detection of the p-value column."""
    strict = [c for c in df.columns if "p" in c.lower() and "one" in c.lower()]
    if strict:
        return strict[0]

    loose = [c for c in df.columns if c.lower().startswith("p")]
    if loose:
        return loose[0]

    logger.warn("No p-one-sided column found. Marking all rows as not significant.")
    return None


def plot_mcqa_boxplot_pdf(
    csv_path: str,
    output_path: str = None,
    use_lace_names: bool = True,
):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    model_name = extract_model_name(csv_path)
    logger.info(f"Detected model: {model_name}")

    # -------------------------
    # LOAD DATA + SIGNIFICANCE
    # -------------------------
    df = pd.read_csv(csv_path)

    pcol = detect_p_column(df)
    if pcol is not None:
        logger.info(f"Using p-value column: {pcol}")
        df["significant"] = df[pcol] < 0.05
    else:
        df["significant"] = False

    df["significant_label"] = df["significant"].map(
        {True: "Significant", False: "Not Significant"}
    )

    # Log the table (keeps original metric names; plot-only renaming happens later)
    table = tabulate(df, headers="keys", tablefmt="github", floatfmt=".4f")
    logger.info("\n=== Summary Data ===\n" + table)

    logger.info("Building box plot PDF figure...")

    # -------------------------
    # SORT METRICS (fixed order)
    # -------------------------
    base_metric_order = ["dlt_core", "dlt_full", "tunit_len", "mdl", "length", "sub_clause"]
    df["complexity_metric"] = pd.Categorical(
        df["complexity_metric"], categories=base_metric_order, ordered=True
    )
    df = df.sort_values("complexity_metric").reset_index(drop=True)

    # -------------------------
    # Emulate a distribution:
    # Δ_mean ± Δ_std → generate fake samples (only for visualization)
    # -------------------------
    samples_per_metric = 500  # for appearance only; does not affect stats
    rows = []
    for _, row in df.iterrows():
        samples = np.random.normal(
            loc=row["delta_mean"],
            scale=row["delta_std"],
            size=samples_per_metric,
        )
        for s in samples:
            rows.append(
                {
                    "metric": row["complexity_metric"],
                    "delta_sample": s,
                    "significant_label": row["significant_label"],
                }
            )
    dist_df = pd.DataFrame(rows)

    # -------------------------
    # Apply DLT → LACE renaming ONLY in dist_df (i.e., only plot labels)
    # -------------------------
    if use_lace_names:
        dist_df["metric"] = dist_df["metric"].replace(DISPLAY_NAME_MAP)
        metric_order = ["lace_core", "lace_full", "tunit_len", "mdl", "length", "sub_clause"]
    else:
        metric_order = base_metric_order

    dist_df["metric"] = pd.Categorical(dist_df["metric"], categories=metric_order, ordered=True)

    # -------------------------
    # FIGURE SETUP
    # -------------------------
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

    palette = {
        "Significant": "#d62728",      # red
        "Not Significant": "#7f7f7f",  # gray
    }

    # -------------------------
    # BOX PLOT
    # -------------------------
    sns.boxplot(
        data=dist_df,
        x="metric",
        y="delta_sample",
        hue="significant_label",
        palette=palette,
        fliersize=1.5,
        linewidth=1.2,
        ax=ax,
    )

    # -------------------------
    # LABELS & TITLE
    # -------------------------
    ax.set_title(
        f"MCQA Syntactic Sensitivity by Metric (Boxplot): {model_name}",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Syntactic Metric", fontsize=12)
    ax.set_ylabel("Δ Accuracy (random − hard)", fontsize=12)

    plt.xticks(rotation=45, ha="right")

    # Remove duplicated legend entries if boxplot creates duplicates
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), title="Significance (p < 0.05)")

    plt.tight_layout()

    # -------------------------
    # SAVE VECTOR PDF
    # -------------------------
    if output_path is None:
        output_path = f"{model_name}_mcqa_boxplot.pdf"

    out_path = Path(output_path)

    fig.patch.set_alpha(0.0)
    plt.savefig(out_path, format="pdf", transparent=True, bbox_inches="tight")

    logger.info(f"Saved vectorized BOX PLOT PDF → {out_path}")

    return ax


def main(csv_path: str, output_path: str = None, use_lace_names: bool = True):
    return plot_mcqa_boxplot_pdf(
        csv_path=csv_path,
        output_path=output_path,
        use_lace_names=use_lace_names,
    )


if __name__ == "__main__":
    Fire(main)
