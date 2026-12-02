import os
from typing import Optional

import fire
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def make_plots(
    csv_path: str,
    output_dir: str,
    outfile_path:str,
    style: Optional[str] = "whitegrid",
    heatmap: bool = True,
) -> None:
    logger.info("Starting plot generation")

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    df["Coefficient"] = df["Coefficient"].astype(float)
    df["Significant"] = df["Significant"].astype(bool)

    sns.set_theme(style=style)

    # =========================
    # FOREST PLOT
    # =========================
    logger.info("Generating forest plot")

    datasets = list(df["Dataset"].unique())
    metrics = list(df["Metric"].unique())
    models = list(df["Model"].unique())

    palette = dict(zip(metrics, sns.color_palette("deep", len(metrics))))

    # vertical offsets (dodge)
    if len(metrics) == 2:
        offsets = {metrics[0]: -0.15, metrics[1]: 0.15}
    else:
        offsets = {
            m: (-0.2 + i * (0.4 / max(len(metrics) - 1, 1)))
            for i, m in enumerate(metrics)
        }

    y_positions = {m: i for i, m in enumerate(models)}

    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(5 * len(datasets), 4),
        sharex=True,
        sharey=True
    )

    if len(datasets) == 1:
        axes = [axes]

    # ---- plotting ----
    for ax, dataset in zip(axes, datasets):
        sub = df[df["Dataset"] == dataset]

        for metric in metrics:
            metric_df = sub[sub["Metric"] == metric]

            for _, row in metric_df.iterrows():
                base_y = y_positions[row["Model"]]
                y = base_y + offsets[metric]

                marker = "*" if row["Significant"] else "o"

                ax.scatter(
                    row["Coefficient"],
                    y,
                    color=palette[metric],
                    marker=marker,
                    s=100 if row["Significant"] else 60,
                    edgecolor="black",
                    linewidth=0.6,
                    zorder=3
                )

        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_title(dataset)
        ax.set_xlabel("Coefficient (β₂)")

    # ---- FIX Y-AXIS LABELS (CORRECT WAY) ----
    # set ticks globally first
    for ax in axes:
        ax.set_yticks(list(y_positions.values()))

    # then control visibility
    for i, ax in enumerate(axes):
        if i == 0:
            ax.set_yticklabels(models)
            ax.set_ylabel("Model")
            ax.tick_params(axis="y", labelleft=True)
        else:
            ax.tick_params(axis="y", labelleft=False)

    # =========================
    # LEGEND
    # =========================
    logger.info("Adding legend")

    color_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="",
            markerfacecolor=palette[m],
            markeredgecolor="black",
            label=m,
            markersize=8
        )
        for m in metrics
    ]

    shape_handles = [
        Line2D([0], [0], marker="o", linestyle="", color="black", label="Not significant", markersize=8),
        Line2D([0], [0], marker="*", linestyle="", color="black", label="Significant", markersize=10),
    ]

    legend_handles = color_handles + shape_handles

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False
    )

    fig.subplots_adjust(top=0.82, wspace=0.12)

    coef_path = os.path.join(output_dir, outfile_path)

    plt.savefig(
        coef_path,
        format="pdf",
        transparent=True,
        bbox_inches="tight"
    )
    plt.close()

    logger.info(f"Saved coefficient plot to: {coef_path}")

    if not heatmap:
        return

    # =========================
    # HEATMAP
    # =========================
    logger.info("Generating heatmap")

    df["Metric_Dataset"] = df["Metric"] + "\n" + df["Dataset"]

    heatmap_data = df.pivot(
        index="Model",
        columns="Metric_Dataset",
        values="Coefficient"
    )

    sig_mask = df.pivot(
        index="Model",
        columns="Metric_Dataset",
        values="Significant"
    )

    annot = sig_mask.applymap(lambda x: "★" if x else "")

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        heatmap_data,
        cmap="RdBu_r",
        center=0,
        annot=annot,
        fmt="",
        linewidths=0.5,
        cbar_kws={"label": "Coefficient (β₂)"},
    )

    plt.xlabel("Metric / Dataset")
    plt.ylabel("Model")
    plt.title("Coefficient Sign and Significance")

    plt.tight_layout()

    heatmap_path = os.path.join(output_dir, "significance_heatmap.pdf")

    plt.savefig(
        heatmap_path,
        format="pdf",
        transparent=True,
        bbox_inches="tight"
    )
    plt.close()

    logger.info(f"Saved heatmap to: {heatmap_path}")
    logger.info("Done")


if __name__ == "__main__":
    fire.Fire(make_plots)
