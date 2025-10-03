#!/usr/bin/env python3
import json
from pathlib import Path
from typing import List, Dict, Any, Union
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from fire import Fire

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses

logger = CustomLogger(__name__)

# -----------------------
# Metric helpers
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

def compute_all_metrics(text: str) -> dict:
    return {
        "dlt_core": safe_compute(compute_dlt_core, text, "DLT-Core"),
        "dlt_full": safe_compute(compute_dlt_full, text, "DLT-Full"),
        "tunit_len": safe_compute(compute_mean_tunit_length, text, "T-unit length"),
        "mdl": safe_compute(compute_mean_dependency_length, text, "MDL"),
        "sub_clause": safe_compute(count_subordinate_clauses, text, "Subordinate Clauses"),
        "length": safe_compute(lambda t: len(t.split(" ")), text, "Length"),
    }

# -----------------------
# Load data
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
    return data

# -----------------------
# Plot Surprisal vs Complexity
# -----------------------
def plot_surprisal_vs_complexity(
    input_path: str,
    output_path: str = "surprisal_vs_complexity_grid.pdf",
    text_field: str = "question",
):
    records = load_records(input_path)

    rows = []
    for rec in tqdm(records, desc="Computing metrics"):
        text = rec.get(text_field, "")
        metrics = compute_all_metrics(text)
        base = {
            "id": rec.get("id", None),
            "surprisal": float(rec.get("surprisal", 0.0)),
        }
        base.update(metrics)
        rows.append(base)

    df = pd.DataFrame(rows)

    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]

    # Multi-panel plot
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))  # 2x3 grid
    axes = axes.flatten()

    for i, m in enumerate(metric_names):
        ax = axes[i]
        sns.scatterplot(data=df, x=m, y="surprisal", alpha=0.4, ax=ax)
        sns.regplot(data=df, x=m, y="surprisal", scatter=False, color="red", ax=ax)
        ax.set_title(f"Surprisal vs {m}")
        ax.set_xlabel(m)
        ax.set_ylabel("Surprisal")

    plt.tight_layout()
    plt.savefig(output_path, format="pdf", bbox_inches="tight", transparent=True)
    logger.info(f"Saved plot to {output_path}")

# -----------------------
# CLI
# -----------------------
def main(input_path: str, output_path: str = "surprisal_vs_complexity_grid.pdf"):
    return plot_surprisal_vs_complexity(input_path, output_path)

if __name__ == "__main__":
    Fire(main)
