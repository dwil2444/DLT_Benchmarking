#!/usr/bin/env python3
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from fire import Fire

from utils.logger import CustomLogger
logger = CustomLogger(__name__).logger


# ----------------------------------------------------
# Helpers
# ----------------------------------------------------
def extract_model_name(path: Path):
    """
    Extract model from (dataset)_(model)_base_instruct_slopes.csv
    Example: supergpqa_llama_base_instruct_slopes.csv → llama
    """
    m = re.match(r"^[^_]+_([^_]+)_base_instruct_slopes\\.csv$", path.name)
    return m.group(1) if m else path.stem


def find_slope_files(dir_path: Path):
    """Return all *_base_instruct_slopes.csv files"""
    return sorted([p for p in dir_path.glob("*_base_instruct_slopes.csv")])


# ----------------------------------------------------
# MAIN PLOTTING
# ----------------------------------------------------
def plot_dual_space(
    dir_path: str,
    output_path: str = "dual_space_base_instruct.pdf",
):
    dir_path = Path(dir_path)
    files = find_slope_files(dir_path)

    if not files:
        logger.error(f"No *_base_instruct_slopes.csv found in {dir_path}")
        return

    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            logger.error(f"Failed to read {f.name}: {e}")
            continue

        # DO NOT override model column if present in CSV
        guessed = extract_model_name(f)
        if "model" not in df.columns:
            df["model"] = guessed

        frames.append(df)

    if not frames:
        logger.error("No valid CSVs loaded.")
        return

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"Loaded {len(df)} rows from {len(frames)} files.")

    # ---- Pair base/instruct rows ----
    paired = (
        df.pivot_table(
            index=["model", "metric"],
            columns="condition",
            values=["slope", "intercept"]
        )
        .dropna()
        .reset_index()
    )

    paired.columns = [
        f"{var}_{cond}" if cond else var
        for var, cond in paired.columns
    ]

    logger.info(f"Paired rows: {len(paired)}")

    # ----------------------------------------------------
    # Only DLT-Core + DLT-Full
    # ----------------------------------------------------
    metrics = ["lace_core", "lace_full"]
    titles = {
        "lace_core": "LACE-Core",
        "lace_full": "LACE-Full",
    }

    sns.set(style="whitegrid", context="paper", font_scale=1.2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes = axes.flatten()

    models = sorted(paired["model"].unique())
    palette = sns.color_palette("Set2", n_colors=len(models))
    color_map = dict(zip(models, palette))

    # ----------------------------------------------------
    # Draw panels
    # ----------------------------------------------------
    for ax, metric in zip(axes, metrics):

        sub = paired[paired["metric"] == metric]
        if sub.empty:
            ax.set_visible(False)
            continue

        # Visible axis lines (to show sign flips)
        ax.axvline(0, color="black", linewidth=1.0, linestyle="-", alpha=0.6)
        ax.axhline(0, color="black", linewidth=1.0, linestyle="-", alpha=0.6)

        x_range = sub["slope_instruct"].max() - sub["slope_instruct"].min()
        y_range = sub["intercept_instruct"].max() - sub["intercept_instruct"].min()
        x_offset = 0.02 * x_range if x_range > 0 else 0.02
        y_offset = 0.02 * y_range if y_range > 0 else 0.02

        for _, row in sub.iterrows():
            color = color_map[row["model"]]

            # Arrow
            ax.annotate(
                "",
                xy=(row["slope_instruct"], row["intercept_instruct"]),
                xytext=(row["slope_base"], row["intercept_base"]),
                arrowprops=dict(
                    arrowstyle="->",
                    linestyle=":",
                    lw=1.4,
                    color=color,
                ),
            )

            # Base (hollow)
            ax.scatter(
                row["slope_base"], row["intercept_base"],
                facecolor="none",
                edgecolor=color,
                marker="o",
                s=60,
                linewidth=1.2,
            )

            # Instruct (filled)
            ax.scatter(
                row["slope_instruct"], row["intercept_instruct"],
                facecolor=color,
                edgecolor="black",
                marker="D",
                s=70,
                linewidth=0.8,
            )

            # Model label
            ax.text(
                row["slope_instruct"] + x_offset,
                row["intercept_instruct"] + y_offset,
                row["model"],
                fontsize=9,
                color=color,
                weight="bold",
            )

        ax.set_title(titles[metric], fontsize=13)
        ax.set_xlabel("Slope")
        ax.set_ylabel("Intercept")
        ax.grid(True, linewidth=0.3, alpha=0.7)

    # ----------------------------------------------------
    # Legends (moved below with clean spacing)
    # ----------------------------------------------------
    shape_handles = [
        plt.Line2D([], [], marker="o", color="black", markerfacecolor="none",
                   markersize=7, linestyle="None", label="Base"),
        plt.Line2D([], [], marker="D", color="black", markerfacecolor="black",
                   markersize=7, linestyle="None", label="Instruct"),
    ]

    color_handles = [
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=color_map[m],
                   markeredgecolor="black", markersize=8, label=m)
        for m in models
    ]

    # More bottom padding for legends
    plt.subplots_adjust(bottom=0.28)

    # Shapes legend
    leg1 = fig.legend(
        handles=shape_handles,
        loc="lower center",
        bbox_to_anchor=(0.25, 0.12),
        ncol=2,
        frameon=False,
    )

    # Model color legend
    leg2 = fig.legend(
        handles=color_handles,
        loc="lower center",
        bbox_to_anchor=(0.75, 0.12),
        ncol=len(models),
        frameon=False,
    )

    fig.add_artist(leg1)

    plt.suptitle(
        "Base → Instruct Movement in Slope–Intercept Space",
        fontsize=15,
        y=0.99,
    )

    # ----------------------------------------------------
    # Save
    # ----------------------------------------------------
    out = Path(output_path)
    fig.savefig(out, bbox_inches="tight", transparent=True)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close()

    logger.info(f"[✓] Saved dual-space plot → {out}")


# ----------------------------------------------------
# CLI
# ----------------------------------------------------
def main(dir_path: str, output_path: str = "dual_space_base_instruct.pdf"):
    plot_dual_space(dir_path, output_path)


if __name__ == "__main__":
    Fire(main)
