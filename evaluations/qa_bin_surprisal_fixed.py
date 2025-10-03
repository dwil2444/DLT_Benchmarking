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
from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses

logger = CustomLogger(__name__)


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

def compute_all_metrics(text: str) -> dict:
    return {
        "dlt_core": safe_compute(compute_dlt_core, text, "DLT-Core"),
        "dlt_full": safe_compute(compute_dlt_full, text, "DLT-Full"),
        "tunit_len": safe_compute(compute_mean_tunit_length, text, "T-unit length"),
        "mdl": safe_compute(compute_mean_dependency_length, text, "MDL"),
        "sub_clause": safe_compute(count_subordinate_clauses, text, "Subordinate Clauses"),
        "length": safe_compute(lambda t: len(t.split(" ")), text, "Length"),
    }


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


def fixed_bins(series: pd.Series, n_bins: int) -> pd.Series:
    """
    Create fixed-width bins using pd.cut instead of quantile bins.
    """
    try:
        return pd.cut(series, bins=n_bins, labels=False, include_lowest=True) + 1
    except ValueError as e:
        logger.error(f"Could not bin series: {e}")
        return pd.Series([None] * len(series))


def evaluate_surprisal_per_bin(
    input_path: str,
    output_dir: str = "bin_surprisal_out",
    text_field: str = "question",
    n_bins: int = 10,
    plot_filename: str = "surprisal_by_complexity_bins_fixed.pdf",
    csv_filename: str = "bin_surprisal_stats_fixed.csv",
    title: str = "Mean Surprisal vs. Complexity (Fixed Bins)",
    palette: str = "deep",
):
    os.makedirs(output_dir, exist_ok=True)
    records = load_records(input_path)

    rows = []
    for rec in tqdm(records, desc="Evaluating Surprisal vs. Complexity"):
        text = rec.get(text_field, "")
        metrics = compute_all_metrics(text)
        surprisal_val = float(rec.get("surprisal", 0.0))
        base = {
            "id": rec.get("id", None),
            "text_field": text_field,
            "surprisal": surprisal_val,
        }
        base.update(metrics)
        rows.append(base)

    df = pd.DataFrame(rows)

    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]
    long_frames = []
    for m in metric_names:
        if df[m].nunique(dropna=True) <= 1:
            logger.warning(f"Metric '{m}' is constant; skipping binning.")
            continue
        bins = fixed_bins(df[m], n_bins=n_bins)
        tmp = df[["id", "surprisal", m]].copy()
        tmp["metric"] = m
        tmp["bin"] = bins.astype("Int64")  # nullable int
        long_frames.append(tmp)

    if not long_frames:
        raise RuntimeError("All metrics were degenerate; no bins to evaluate.")

    long_df = pd.concat(long_frames, ignore_index=True)

    # Aggregate stats per (metric, bin)
    agg = (
        long_df.dropna(subset=["bin"])
        .groupby(["metric", "bin"])
        .agg(
            n=("surprisal", "size"),
            mean_surprisal=("surprisal", "mean"),
            std_surprisal=("surprisal", "std"),
        )
        .reset_index()
    )
    agg["sem_surprisal"] = agg["std_surprisal"] / agg["n"]**0.5
    agg = agg.sort_values(by=["metric", "bin"]).reset_index(drop=True)

    # Save CSV
    csv_path = Path(output_dir) / csv_filename
    agg.to_csv(csv_path, index=False)
    logger.info(f"Saved surprisal bin stats to {csv_path}")

    # Plot with variance bands
    sns.set(style="whitegrid")
    plt.figure(figsize=(10, 6))

    all_y = []  # collect y-values for range limits
    for metric, sub in agg.groupby("metric"):
        x = sub["bin"]
        y = sub["mean_surprisal"]
        err = sub["sem_surprisal"]

        plt.plot(x, y, marker=None, label=metric)
        plt.fill_between(x, y - err, y + err, alpha=0.2)

        all_y.extend((y - err).tolist())
        all_y.extend((y + err).tolist())

    # Dynamically limit y-axis with margin
    if all_y:
        y_min, y_max = min(all_y), max(all_y)
        margin = 0.05 * (y_max - y_min if y_max > y_min else 1)
        plt.ylim(y_min - margin, y_max + margin)

    plt.xlabel(f"Complexity Bin (fixed ranges, 1–{n_bins})")
    plt.ylabel("Mean Surprisal")
    plt.title(title)
    plt.xticks(sorted(agg["bin"].unique()))
    plt.legend(title="Metric", loc="best")
    plt.tight_layout()
    plot_path = Path(output_dir) / plot_filename
    plt.savefig(plot_path, format="pdf", bbox_inches="tight", transparent=True)
    logger.info(f"Saved plot to {plot_path}")

    logger.info("\n=== Mean Surprisal by Metric & Bin (± SEM) ===")
    logger.info(agg.to_string(index=False))


def main(
    input_path: str,
    output_dir: str = "bin_surprisal_out",
    text_field: str = "sentence",
    n_bins: int = 10,
    title: str = None,
    palette: str = "deep",
):
    if title is None:
        title = f"Mean Surprisal vs. {text_field.capitalize()} Complexity (Fixed Bins)"
    return evaluate_surprisal_per_bin(
        input_path=input_path,
        output_dir=output_dir,
        text_field=text_field,
        n_bins=int(n_bins),
        title=title,
        palette=palette,
    )


if __name__ == "__main__":
    Fire(main)
