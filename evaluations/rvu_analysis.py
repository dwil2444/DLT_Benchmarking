#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Union
import pandas as pd
import numpy as np
from tqdm import tqdm
from fire import Fire
from tabulate import tabulate
from scipy.stats import ttest_rel
from spacy.lang.en.stop_words import STOP_WORDS
#from lexicalrichness import LexicalRichness

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from utils.entropy_complexity_tradeoff import compute_lexical_complexity_freq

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

def compute_all_metrics(text: str) -> dict:
    return {
        "dlt_core": safe_compute(compute_dlt_core, text, "DLT-Core"),
        "dlt_full": safe_compute(compute_dlt_full, text, "DLT-Full"),
        "tunit_len": safe_compute(compute_mean_tunit_length, text, "T-unit length"),
        "mdl": safe_compute(compute_mean_dependency_length, text, "MDL"),
        "sub_clause": safe_compute(count_subordinate_clauses, text, "Subordinate Clauses"),
        "length": safe_compute(lambda t: len(t.split()), text, "Length"),
    }

# -----------------------
# Lexical complexity utils
# -----------------------

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def tokenize_words(text: str):
    return _WORD_RE.findall(text)

def compute_lexical_complexity(text: str) -> dict:
    tokens = tokenize_words(text)
    if not tokens:
        return {"lex_ttr": 0.0, "lex_density": 0.0, "avg_word_len": 0.0}

    ttr = len(set(t.lower() for t in tokens)) / len(tokens)
    content = [t for t in tokens if t.lower() not in STOP_WORDS]
    density = len(content) / len(tokens)
    avg_len = np.mean([len(t) for t in tokens])
    return {"lex_ttr": ttr, "lex_density": density, "avg_word_len": avg_len}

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
# R vs U Robust Analysis (with optional lexical control)
# -----------------------

def r_vs_u_analysis(
    input_path: str,
    value_field: str = "entropy",  # or "surprisal"
    n_bins: int = 10,
    n_reps: int = 100,
    seed: int = 42,
    output_dir: str = "rvsu_out",
    control_for_lexical: bool = True,
):
    np.random.seed(seed)
    records = load_records(input_path)
    os.makedirs(output_dir, exist_ok=True)

    # Compute syntactic + lexical metrics
    rows = []
    for rec in tqdm(records, desc=f"Computing metrics ({value_field})"):
        text = rec.get("question", "")
        syntactic = compute_all_metrics(text)
        lexical = compute_lexical_complexity_freq(text)
        val = float(rec.get(value_field, 0.0))
        base = {"id": rec.get("id", None), value_field: val}
        base.update(syntactic)
        base.update(lexical)
        rows.append(base)

    df = pd.DataFrame(rows)

    # Lexical control: keep middle quartiles of TTR and avg word length
    if control_for_lexical: # TODO: Caroline
        q_low_ttr, q_high_ttr = df["avg_lexical_complexity"].quantile([0.25, 0.75])
        #q_low_len, q_high_len = df["avg_word_len"].quantile([0.25, 0.75])
        mask = (
            df["avg_lexical_complexity"].between(q_low_ttr, q_high_ttr)
            #& df["avg_word_len"].between(q_low_len, q_high_len)
        )
        df = df[mask].reset_index(drop=True)
        logger.info(
            f"Lexical control active: retained {len(df)} samples "
            f"({mask.mean() * 100:.2f}% of total)"
        )

    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]

    results = []
    all_diffs = []

    for m in metric_names:
        if df[m].nunique(dropna=True) <= 1:
            logger.error(f"Metric '{m}' is constant; skipping R vs U.")
            continue

        tmp = df[["id", value_field, m]].copy()
        tmp["bin"] = pd.cut(tmp[m], bins=n_bins, labels=False, include_lowest=True)
        tmp = tmp.dropna(subset=["bin"])
        tmp["bin"] = tmp["bin"].astype(int)

        bin_counts = tmp["bin"].value_counts().sort_index()
        min_bin_size = bin_counts.min()

        if min_bin_size < 2:
            logger.error(f"Metric '{m}': too few samples in one or more bins, skipping.")
            continue

        diffs = []
        for rep in range(n_reps):
            # U set: balanced sampling per bin
            U_parts = [tmp[tmp["bin"] == b].sample(n=min_bin_size) for b in sorted(tmp["bin"].unique())]
            U_df = pd.concat(U_parts, ignore_index=True)

            # R set: random sample of equal total size
            total_size = len(U_df)
            R_df = tmp.sample(n=total_size)

            diffs.append(R_df[value_field].mean() - U_df[value_field].mean())

        diffs = np.array(diffs)
        mean_diff = diffs.mean()
        std_diff = diffs.std(ddof=1)
        cohen_d = mean_diff / std_diff if std_diff > 0 else 0.0
        t_stat, p_val = ttest_rel(diffs, np.zeros_like(diffs))

        results.append([
            m,
            total_size,
            n_reps,
            mean_diff,
            std_diff,
            cohen_d,
            p_val,
        ])

        for i, d in enumerate(diffs):
            all_diffs.append({"metric": m, "rep": i, "diff": d})

    # Report
    if results:
        table = tabulate(
            results,
            headers=[
                "Metric",
                "N (R=U)",
                "Reps",
                f"Mean Δ(R-U) {value_field}",
                "Std Δ",
                "Cohen's d",
                "p-value",
            ],
            tablefmt="github",
            floatfmt=".4f",
        )
        logger.info(f"\n=== R vs U Robust Analysis ({value_field}) ===\n" + table)

        diffs_df = pd.DataFrame(all_diffs)
        diffs_path = Path(output_dir) / f"rvsu_diffs_{value_field}.csv"
        diffs_df.to_csv(diffs_path, index=False)
        logger.info(f"Saved per-repetition diffs to {diffs_path}")
    else:
        logger.error("No valid metrics for R vs U analysis.")

# -----------------------
# CLI
# -----------------------

def main(
    input_path: str,
    value_field: str = "entropy",
    n_bins: int = 10,
    n_reps: int = 100,
    seed: int = 42,
    output_dir: str = "rvsu_out",
    control_for_lexical: bool = True,
):
    return r_vs_u_analysis(
        input_path=input_path,
        value_field=value_field,
        n_bins=n_bins,
        n_reps=n_reps,
        seed=seed,
        output_dir=output_dir,
        control_for_lexical=control_for_lexical,
    )

if __name__ == "__main__":
    Fire(main)
