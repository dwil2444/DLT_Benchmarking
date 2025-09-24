#!/usr/bin/env python3
import json
from pathlib import Path
from typing import List, Dict, Any, Union
from tqdm import tqdm
import pandas as pd
from scipy import stats
import statsmodels.api as sm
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


def evaluate_entropy_continuous(input_path: str, csv_filename: str = "continuous_entropy_stats.csv"):
    records = load_records(input_path)

    rows = []
    for rec in tqdm(records, desc="Computing metrics"):
        text = rec.get("question", "")
        metrics = compute_all_metrics(text)
        entropy_val = float(rec.get("entropy", 0.0))
        base = {"id": rec.get("id", None), "entropy": entropy_val}
        base.update(metrics)
        rows.append(base)

    df = pd.DataFrame(rows)
    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]
    stats_rows = []

    for m in metric_names:
        if df[m].nunique(dropna=True) <= 1:
            logger.error(f"Metric '{m}' is constant; skipping.")
            continue

        # Spearman correlation
        rho, rho_p = stats.spearmanr(df[m], df["entropy"], nan_policy="omit")

        # Linear regression with F-test
        X = sm.add_constant(df[m])
        model = sm.OLS(df["entropy"], X, missing="drop").fit()
        f_stat = float(model.fvalue)
        f_p = float(model.f_pvalue)
        r2 = float(model.rsquared)

        stats_rows.append({
            "metric": m,
            "spearman_rho": rho,
            "spearman_p": rho_p,
            "F_stat": f_stat,
            "F_pval": f_p,
            "R2": r2,
            "n": model.nobs,
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(csv_filename, index=False)
    logger.info(f"Saved stats to {csv_filename}")
    logger.info("\n=== Continuous Analysis Results ===")
    logger.info(stats_df.to_string(index=False))


def main(input_path: str,
         csv_filename: str = "continuous_entropy_stats.csv"):
    return evaluate_entropy_continuous(input_path=input_path, csv_filename=csv_filename)


if __name__ == "__main__":
    Fire(main)
