#!/usr/bin/env python3
"""
Summarize ΔF1 results for a single model across datasets *and* syntactic metrics.

Each CSV file in the directory should correspond to a dataset, e.g.:
  qa_srl_hard_vs_random_summary.csv
  quoref_hard_vs_random_summary.csv
  squad_hard_vs_random_summary.csv

Outputs a Markdown-style summary table (or LaTeX rows) with ΔF1 (±SE) per syntactic metric.
"""

import os
import re
import pandas as pd
from pathlib import Path
from tabulate import tabulate
import numpy as np
from fire import Fire


def summarize_model_detailed(model_name: str, results_dir: str):
    results_dir = Path(results_dir)
    csv_files = list(results_dir.glob("*hard_vs_random_summary.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_hard_vs_random_summary.csv files found in {results_dir}")

    rows = []
    for csv_path in csv_files:
        # Infer dataset name
        dataset_match = re.match(r"([a-zA-Z0-9_-]+)_hard_vs_random_summary\.csv", csv_path.name)
        dataset = dataset_match.group(1).upper().replace("_", "-") if dataset_match else csv_path.stem

        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        # Compute SE and aggregate per syntactic metric
        df = df[df["perf_metric"] == "f1"]
        df["sem"] = df["delta_std"] / np.sqrt(df["n_reps"])
        agg = (
            df.groupby("complexity_metric")
            .agg(delta_mean=("delta_mean", "mean"),
                 sem=("sem", "mean"),
                 n_hard=("n_hard", "mean"),
                 sig=("p_one_sided", lambda p: (p < 0.05).mean() * 100))
            .reset_index()
        )

        # For display: bold if significant (>50% of runs p<0.05)
        for _, row in agg.iterrows():
            metric = row["complexity_metric"]
            val = f"{row['delta_mean']:.3f} ± {row['sem']:.3f}"
            if row["sig"] > 50:
                val = f"**{val}**"
            n_hard = int(round(row["n_hard"]))
            sig = f"{row['sig']:.0f}%"
            rows.append([dataset, metric, val, n_hard, sig])

    # Sort by dataset then syntactic metric
    rows = sorted(rows, key=lambda x: (x[0], x[1]))

    # Markdown-style table
    headers = ["Dataset", "Syntactic Metric", "ΔF1 (±SE)", "nₕ", "p<0.05 (%)"]
    print(f"\n### Model: {model_name}\n")
    print(tabulate(rows, headers=headers, tablefmt="github"))


def main(model_name: str, results_dir: str):
    summarize_model_detailed(model_name, results_dir)


if __name__ == "__main__":
    Fire(main)
