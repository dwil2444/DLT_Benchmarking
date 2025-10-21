#!/usr/bin/env python3
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Union
from tqdm import tqdm
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from fire import Fire
from scipy.stats import skew
from tabulate import tabulate

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from complexity_metrics.tokenizer_length import compute_tokenizer_length


logger = CustomLogger(__name__)


# -----------------------
# Complexity metric utils
# -----------------------

def compute_dlt_core(text: str) -> float:
    return compute_dlt_complexity_normalized(text, full=False)["total"]

def compute_dlt_full(text: str) -> float:
    return compute_dlt_complexity_normalized(text, full=True)["total"]

def safe_compute(func, text: str, key: str, default: float = 0.0) -> float:
    try:
        return float(func(text))
    except Exception as e:
        logger.error(f"{key} failed on: {text[:80]}... ({e})")
        return default

def compute_all_metrics(text: str, model_name: str = None) -> dict:
    metrics = {
        "dlt_core": safe_compute(compute_dlt_core, text, "DLT-Core"),
        "dlt_full": safe_compute(compute_dlt_full, text, "DLT-Full"),
        "tunit_len": safe_compute(compute_mean_tunit_length, text, "T-unit length"),
        "mdl": safe_compute(compute_mean_dependency_length, text, "MDL"),
        "sub_clause": safe_compute(count_subordinate_clauses, text, "Subordinate Clauses"),
    }

    if model_name:
        metrics["length"] = safe_compute(
            lambda t: compute_tokenizer_length(t, model_name), text, "Tokenized Length"
        )
    else:
        metrics["length"] = safe_compute(
            lambda t: len(t.split()), text, "Whitespace Length"
        )

    return metrics


# -----------------------
# Data loading
# -----------------------

def load_records(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            data = json.load(f)
        else:
            data = [json.loads(line) for line in f if line.strip()]
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON array or JSONL")
    return data


# -----------------------
# Plotting + Stats
# -----------------------

def plot_complexity_distributions(
    input_path: str,
    output_dir: str = "complexity_distributions_out",
    text_field: str = "question",
    plot_filename: str = "complexity_distributions.pdf",
    stats_filename: str = "complexity_stats.csv",
    palette: str = "deep",
    model_name: str = None,
):
    os.makedirs(output_dir, exist_ok=True)
    records = load_records(input_path)

    rows = []
    for rec in tqdm(records, desc="Computing complexity metrics"):
        text = rec.get(text_field, "")
        metrics = compute_all_metrics(text, model_name=model_name)
        base = {"id": rec.get("id", None)}
        base.update(metrics)
        rows.append(base)

    df = pd.DataFrame(rows)

    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]

    sns.set(style="whitegrid", palette=palette)

    n_metrics = len(metric_names)
    ncols = 3
    nrows = int((n_metrics + ncols - 1) // ncols)

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(14, 8), sharey=False, constrained_layout=True
    )

    axes = axes.flatten()

    stats_rows = []
    for ax, m in zip(axes, metric_names):
        if df[m].nunique(dropna=True) <= 1:
            logger.warning(f"Metric '{m}' is constant; skipping plot and stats.")
            ax.axis("off")
            continue

        # Plot distribution
        sns.histplot(df[m], ax=ax, bins=30, stat="density", color="steelblue", alpha=0.3)
        sns.kdeplot(df[m], ax=ax, fill=True, color="steelblue", lw=2)

        ax.set_title(m, fontsize=12, fontweight="bold")
        ax.set_xlabel("Complexity score", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        sns.despine(ax=ax)

        # Summary stats
        values = df[m].dropna()
        stats_rows.append({
            "metric": m,
            "n": len(values),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "min": values.min(),
            "max": values.max(),
            "skewness": skew(values),
        })

    # Hide unused subplots
    for i in range(len(metric_names), len(axes)):
        axes[i].axis("off")

    # Save plots
    plot_path = Path(output_dir) / plot_filename
    plt.savefig(plot_path, format="pdf", bbox_inches="tight", transparent=True)
    logger.info(f"Saved complexity distribution plots to {plot_path}")

    # Save stats CSV
    stats_df = pd.DataFrame(stats_rows)
    stats_path = Path(output_dir) / stats_filename
    stats_df.to_csv(stats_path, index=False)
    logger.info(f"Saved complexity summary stats to {stats_path}")

    # Log skewness values as a Markdown table
    table_data = []
    for _, row in stats_df.iterrows():
        flag = "⚠️ HIGH SKEW" if abs(row["skewness"]) > 1 else ""
        table_data.append([row["metric"], f"{row['skewness']:.3f}", flag])

    md_table = tabulate(table_data, headers=["Metric", "Skewness", "Flag"], tablefmt="github")
    logger.info("\n=== Skewness per Metric (Markdown Table) ===\n" + md_table)


def main(
    input_path: str,
    output_dir: str,
    text_field: str = "question",
    plot_filename: str = "complexity_distributions.pdf",
    stats_filename: str = "complexity_stats.csv",
    palette: str = "deep",
    model_name: str = None,
):
    return plot_complexity_distributions(
        input_path=input_path,
        output_dir=output_dir,
        text_field=text_field,
        plot_filename=plot_filename,
        stats_filename=stats_filename,
        palette=palette,
        model_name=model_name,
    )


if __name__ == "__main__":
    Fire(main)
