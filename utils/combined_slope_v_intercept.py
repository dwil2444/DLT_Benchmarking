#!/usr/bin/env python3
import re
from pathlib import Path
from typing import List
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from fire import Fire
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


# -----------------------
# Helpers
# -----------------------

def extract_model_name(filename: str) -> str:
    """Extract model name assuming pattern like 'quoref_MODEL_entropy_complexity.csv'."""
    m = re.match(r"^[^_]+_([^_]+)_", filename)
    return m.group(1) if m else Path(filename).stem


def find_csvs(dir_path: Path) -> List[Path]:
    """Return all CSV files in a directory."""
    return sorted([p for p in dir_path.glob("*.csv") if p.is_file()])


# -----------------------
# Main plotting
# -----------------------

def plot_slope_shift_dlt(
    dir_path: str,
    output_path: str = "slope_shift_dlt.pdf",
    target_metric: str = "entropy",
):
    """
    Plot before→after shifts in slope–intercept space.
    Top row = DLT-Core, Bottom row = DLT-Full.
    Each arrow shows how a model moved from 'before' to 'after'.
    Legend: hollow circle = before, filled diamond = after (left block),
    color patches = models (right block).
    """
    dir_path = Path(dir_path)
    if not dir_path.exists():
        logger.error(f"Directory not found: {dir_path}")
        return

    csvs = find_csvs(dir_path)
    if not csvs:
        logger.warning(f"No CSV files found in {dir_path}")
        return

    frames = []
    for csv in csvs:
        try:
            df = pd.read_csv(csv)
        except Exception as e:
            logger.error(f"Failed to read {csv.name}: {e}")
            continue

        required_cols = {"target_metric", "metric", "condition", "slope", "intercept"}
        if not required_cols.issubset(df.columns):
            logger.warning(f"Skipping {csv.name}: missing required cols {required_cols - set(df.columns)}")
            continue

        df = df[df["target_metric"] == target_metric]
        if df.empty:
            continue

        model = extract_model_name(csv.name)
        df["model"] = model
        df["metric"] = df["metric"].replace({"dlt-full": "dlt_full", "dlt-core": "dlt_core"})
        df = df[df["metric"].isin(["dlt_full", "dlt_core"])]

        if not df.empty:
            frames.append(df)

    if not frames:
        logger.error("No data available after filtering. Nothing to plot.")
        return

    all_df = pd.concat(frames, ignore_index=True)
    logger.info(
        f"Loaded {len(all_df)} rows from {len(frames)} files for target_metric='{target_metric}'. "
        f"Models: {', '.join(sorted(all_df['model'].unique()))}"
    )


    # -----------------------
    # Prepare before-after pairs
    # -----------------------
    paired = (
        all_df.pivot_table(
            index=["model", "metric"],
            columns="condition",
            values=["slope", "intercept"]
        )
        .dropna()
        .reset_index()
    )

    if paired.empty:
        logger.error("No models have both 'before' and 'after' data. Nothing to plot.")
        return

    paired.columns = [
        "model", "metric",
        "intercept_before", "intercept_after",
        "slope_before", "slope_after"
    ]

    # -----------------------
    # Plot setup
    # -----------------------
    sns.set(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams.update({
        "font.family": "serif",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 9), sharex=False, sharey=False)
    plt.subplots_adjust(hspace=0.35, bottom=0.22, top=0.9)

    metrics = [("dlt_core", "(a) DLT-Core"), ("dlt_full", "(b) DLT-Full")]
    models = sorted(paired["model"].unique())
    palette = sns.color_palette("Set2", n_colors=len(models))
    color_map = dict(zip(models, palette))

    # -----------------------
    # Plot each metric panel
    # -----------------------
    for ax, (metric_key, title) in zip(axes, metrics):
        sub = paired[paired["metric"] == metric_key]
        if sub.empty:
            logger.warning(f"No data for {metric_key}.")
            continue

        # Compute dynamic offsets for label placement
        x_range = sub["slope_after"].max() - sub["slope_after"].min()
        y_range = sub["intercept_after"].max() - sub["intercept_after"].min()
        x_offset = 0.02 * x_range if x_range > 0 else 0.02
        y_offset = 0.02 * y_range if y_range > 0 else 0.02

        for _, row in sub.iterrows():
            color = color_map[row["model"]]

            # Arrow showing movement (before → after)
            ax.annotate(
                "",
                xy=(row["slope_after"], row["intercept_after"]),
                xytext=(row["slope_before"], row["intercept_before"]),
                arrowprops=dict(
                    arrowstyle="->",
                    linestyle=":",
                    color=color,
                    lw=1.4,
                    alpha=0.9,
                ),
            )

            # Before point (hollow circle)
            ax.scatter(
                row["slope_before"], row["intercept_before"],
                facecolor="none",
                edgecolor=color,
                s=55,
                marker="o",
                linewidth=1.2,
                zorder=3,
            )

            # After point (filled diamond)
            ax.scatter(
                row["slope_after"], row["intercept_after"],
                facecolor=color,
                edgecolor="black",
                s=65,
                marker="D",
                linewidth=0.8,
                zorder=4,
            )

            # Label near "after" marker
            ax.text(
                row["slope_after"] + x_offset,
                row["intercept_after"] + y_offset,
                row["model"],
                fontsize=8,
                color=color,
                ha="left",
                va="bottom",
                fontweight="bold",
                alpha=0.85,
                zorder=5,
            )

        ax.set_title(title, fontsize=12, pad=8)
        ax.set_xlabel(f"Slope (Δ {target_metric.capitalize()} per unit Complexity)", fontsize=10)
        ax.set_ylabel(f"Intercept (Baseline {target_metric.capitalize()})", fontsize=10)
        ax.grid(True, linewidth=0.3, alpha=0.7)

    # -----------------------
    # Dual Legend (Left: Shape; Right: Model Colors)
    # -----------------------
    shape_handles = [
        plt.Line2D([], [], marker="o", color="black", markerfacecolor="none",
                   markersize=6, linestyle="None", label="Before"),
        plt.Line2D([], [], marker="D", color="black", markerfacecolor="black",
                   markersize=6, linestyle="None", label="After")
    ]

    color_handles = [
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=color_map[m],
                   markeredgecolor="black", markersize=7, label=m)
        for m in models
    ]

    # Left block: shapes
    leg1 = fig.legend(
        handles=shape_handles,
        loc="lower center",
        bbox_to_anchor=(0.25, 0.03),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.2,
        handletextpad=0.6,
    )

    # Right block: model colors
    leg2 = fig.legend(
        handles=color_handles,
        loc="lower center",
        bbox_to_anchor=(0.75, 0.03),
        ncol=len(models),
        frameon=False,
        fontsize=9,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    fig.add_artist(leg1)  # ensure both legends are rendered

    # -----------------------
    # Save
    # -----------------------
    fig.suptitle(
        f"Slope–Intercept Movement (Before → After) Across Models\n(target_metric='{target_metric}')",
        fontsize=13,
        y=0.97,
    )

    out_path = Path(output_path)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", transparent=True)
    fig.savefig(output_path.replace(".pdf", ".png"), format="png", bbox_inches="tight", transparent=False)
    fig.savefig(output_path.replace(".pdf", ".svg"), format="svg", bbox_inches="tight", transparent=False)
    plt.close(fig)
    logger.info(f"Saved before→after arrow plot with split legend: {out_path}")


# -----------------------
# CLI
# -----------------------

def main(
    dir_path: str,
    output_path: str = "slope_shift_dlt.pdf",
    target_metric: str = "entropy",
):
    plot_slope_shift_dlt(dir_path, output_path, target_metric)


if __name__ == "__main__":
    Fire(main)
