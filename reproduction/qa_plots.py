"""Plot the alternative-control regressions and tokenizer-length distributions."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns


DATASETS = ["Quoref", "MMLU", "SuperGPQA", "CoLA"]
MODELS = ["OLMo-3-7B", "Qwen-2.5-7B", "Mistral-7B", "LLaMA-3.1-8B"]
METRICS = ["Core", "Full"]
THRESHOLD = 3.84


def _style(grid: bool = False) -> None:
    sns.set_theme(style="whitegrid" if grid else "white", font="serif", font_scale=1.1)
    plt.rcParams.update({
        "font.family": "serif", "axes.labelweight": "bold", "pdf.fonttype": 42,
        "ps.fonttype": 42, "savefig.transparent": True,
    })


def _format_axis(ax, title: str) -> None:
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.tick_params(axis="x", rotation=0, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_facecolor("none")


def plot_baseline_lr(results: pd.DataFrame, baseline_label: str, path: Path) -> None:
    _style()
    palette = {"Core": "#4C72B0", "Full": "#C44E52"}
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8), sharey=False)
    upper = max(float(results["LR"].max()), THRESHOLD) * 1.12
    for ax, model in zip(axes, MODELS):
        sub = results[results["Model"] == model].sort_values(["Dataset", "Metric"])
        sns.barplot(data=sub, x="Dataset", y="LR", hue="Metric", hue_order=METRICS,
                    palette=palette, ax=ax, edgecolor="black", linewidth=0.7)
        ax.axhline(THRESHOLD, color="#d62728", linestyle="--", linewidth=1.5, zorder=3)
        ax.set_xlabel("")
        ax.set_ylabel("Likelihood Ratio (LR)", fontweight="bold")
        ax.set_ylim(0, upper)
        _format_axis(ax, model)
        sns.despine(ax=ax)
        ax.get_legend().remove()

    handles = [Patch(color=palette[metric], label=rf"LACE-{metric} ($\beta_2$)") for metric in METRICS]
    handles.append(Line2D([], [], color="#d62728", linestyle="--", linewidth=1.5,
                          label=r"Significance Threshold ($p=0.05$, LR $\approx$ 3.84)"))
    fig.legend(handles=handles, title=r"$\bf{Metric\ Components\ &\ Significance}$",
               loc="lower center", ncol=3, frameon=True, edgecolor="black", fontsize=10,
               bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(f"LACE Incremental Explanatory Power Beyond {baseline_label}",
                 fontsize=15, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.82, bottom=0.30, wspace=0.32)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_coefficients(results: pd.DataFrame, path: Path) -> None:
    _style()
    palette = {"Core": "#4C72B0", "Full": "#DD8452"}
    offsets = {"Core": -0.15, "Full": 0.15}
    positions = {model: index for index, model in enumerate(reversed(MODELS))}
    min_coef = min(float(results["Coefficient"].min()), 0.0)
    max_coef = max(float(results["Coefficient"].max()), 0.0)
    margin = max(max_coef - min_coef, 0.1) * 0.15

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        sub = results[results["Dataset"] == dataset]
        for metric in METRICS:
            for row in sub[sub["Metric"] == metric].itertuples():
                ax.scatter(row.Coefficient, positions[row.Model] + offsets[metric],
                           color=palette[metric], marker="*" if row.Significant else "o",
                           s=100 if row.Significant else 60, edgecolor="black", linewidth=0.6, zorder=3)
        ax.axvline(0, color=palette["Core"], linestyle="--", linewidth=1.0)
        ax.set_xlabel(r"Coefficient ($\beta_2$)", fontweight="bold")
        ax.set_xlim(min_coef - margin, max_coef + margin)
        _format_axis(ax, dataset)
        ax.grid(True, linewidth=0.8)

    for index, ax in enumerate(axes):
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels(list(reversed(MODELS)))
        ax.tick_params(axis="y", labelleft=index == 0)
    axes[0].set_ylabel("Model", fontweight="bold")

    handles = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=palette[metric],
                      markeredgecolor="black", label=metric, markersize=8) for metric in METRICS]
    handles.extend([
        Line2D([0], [0], marker="o", linestyle="", color="black", label="Not significant", markersize=8),
        Line2D([0], [0], marker="*", linestyle="", color="black", label="Significant", markersize=10),
    ])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.78, wspace=0.12)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_token_lengths(counts: pd.DataFrame, path: Path) -> None:
    _style(grid=True)
    lengths = counts.loc[counts.index.repeat(counts["Count"])].reset_index(drop=True)
    palette = dict(zip(DATASETS, ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]))
    upper = max(float(lengths["Length"].max()) * 1.05, float(lengths["Length"].quantile(0.995)) * 1.15, 1.0)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(22, 4.8), sharey=True)
    mean = {"marker": "D", "markerfacecolor": "black", "markeredgecolor": "white", "markersize": 4}
    for ax, model in zip(axes, MODELS):
        sns.boxplot(data=lengths[lengths["Model"] == model], x="Dataset", y="Length",
                    hue="Dataset", order=DATASETS, hue_order=DATASETS, palette=palette,
                    whis=(0, 100), showmeans=True, meanprops=mean, fliersize=0,
                    linewidth=0.8, legend=False, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("Tokenized length" if ax is axes[0] else "", fontweight="bold")
        ax.set_ylim(0, upper)
        _format_axis(ax, model)
        sns.despine(ax=ax)

    handles = [Patch(color=palette[dataset], label=dataset) for dataset in DATASETS]
    fig.legend(handles=handles, title=r"$\bf{Dataset}$", loc="lower center", ncol=len(DATASETS),
               frameon=True, edgecolor="black", fontsize=10, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Tokenized Sentence Length Distributions", fontsize=15, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.82, bottom=0.30, wspace=0.18)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
