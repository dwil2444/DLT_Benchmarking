#!/usr/bin/env python3
"""
Monte-Carlo test for MCQA:
Top-p syntactically hardest examples vs. random subsets.

Produces:
    {model_name}_hard_vs_random_deltas_all.csv
    {model_name}_hard_vs_random_summary.csv
"""

import json
import os
import re
import string
from pathlib import Path
from typing import List, Dict, Any, Union

import numpy as np
import pandas as pd
from tqdm import tqdm
from fire import Fire
from tabulate import tabulate
from scipy.stats import gaussian_kde

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from complexity_metrics.tokenizer_length import compute_tokenizer_length
from spacy.lang.en.stop_words import STOP_WORDS

logger = CustomLogger(__name__)


# -------------------------------
# Syntactic, Lexical, Helpers
# -------------------------------

def compute_dlt_core(text: str) -> float:
    return compute_dlt_complexity_normalized(text, full=False)["total"]

def compute_dlt_full(text: str) -> float:
    return compute_dlt_complexity_normalized(text, full=True)["total"]

def safe_compute(func, text, key="", default=0.0):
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
    metrics["length"] = (
        safe_compute(lambda t: compute_tokenizer_length(t, model_name), text, "Tokenized Length")
        if model_name else
        safe_compute(lambda t: len(t.split()), text, "Whitespace Length")
    )
    return metrics

# Lexical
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

def get_hdr_mask(series: pd.Series, coverage: float = 0.38):
    series = series.dropna()
    kde = gaussian_kde(series)
    densities = kde(series)
    threshold = np.quantile(densities, 1 - coverage)
    mask = densities >= threshold
    return pd.Series(mask, index=series.index)


# -------------------------------
# Data / Accuracy
# -------------------------------

def load_records(path: Union[str, Path]):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]

LETTER_RE = re.compile(r"[A-Za-z]")

def extract_choice(text: str) -> str:
    if not text:
        return ""
    m = LETTER_RE.search(text.strip())
    return m.group(0).upper() if m else ""

def compute_accuracy(records):
    for rec in records:
        pred = extract_choice(rec.get("model_response", ""))
        gold = (rec.get("gold_answer") or "").strip().upper()
        rec["accuracy"] = float(pred == gold)
    return records


# -------------------------------
# Hard vs Random Monte-Carlo
# -------------------------------

def hard_vs_random_analysis(
    input_path: str,
    model_name: str,
    complexity_metrics=["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"],
    perf_metric="accuracy",
    top_p=0.10,
    n_reps=1000,
    hdr_coverage=0.38,
    control_for_lexical=True,
    output_dir="hard_vs_random_out",
    seed=0,
):

    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)

    # Load + score
    records = load_records(input_path)
    records = compute_accuracy(records)

    # Compute metrics
    rows = []
    for rec in tqdm(records, desc="Computing syntactic + lexical metrics"):
        text = rec.get("question", "")
        syntactic = compute_all_metrics(text, model_name=model_name)
        lexical = compute_lexical_complexity(text)
        row = {"id": rec.get("id")}
        row.update(rec)
        row.update(syntactic)
        row.update(lexical)
        rows.append(row)

    df = pd.DataFrame(rows)

    # HDR lexical control
    if control_for_lexical:
        mask_ttr = get_hdr_mask(df["lex_ttr"], coverage=hdr_coverage)
        mask_len = get_hdr_mask(df["avg_word_len"], coverage=hdr_coverage)
        mask_density = get_hdr_mask(df["lex_density"], coverage=hdr_coverage)
        mask = mask_ttr & mask_len & mask_density
        df = df[mask].reset_index(drop=True)
        logger.info(f"After lexical HDR control: {len(df)} examples remain.")

    summary_rows = []
    all_deltas = []

    # MC analysis
    for comp_metric in complexity_metrics:
        if comp_metric not in df.columns or df[comp_metric].nunique() < 2:
            logger.info(f"Skipping {comp_metric}: insufficient variance.")
            continue

        df_sorted = df.sort_values(comp_metric, ascending=False)
        n_hard = int(np.ceil(top_p * len(df)))
        hard_df = df_sorted.head(n_hard)
        N = len(df)

        logger.info(f"{comp_metric}: top {top_p*100:.1f}% → {n_hard}/{N} examples")

        Y_hard = hard_df[perf_metric].mean()

        deltas = []
        for rep in range(n_reps):
            rand_df = df.sample(n=n_hard, replace=False)
            delta = rand_df[perf_metric].mean() - Y_hard
            deltas.append(delta)
            all_deltas.append({
                "complexity_metric": comp_metric,
                "perf_metric": perf_metric,
                "rep": rep,
                "delta": delta,
                "model_name": model_name,
            })

        deltas = np.array(deltas)
        p_one_sided = (1 + (deltas <= 0).sum()) / (len(deltas) + 1)
        ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])

        summary_rows.append({
            "complexity_metric": comp_metric,
            "perf_metric": perf_metric,
            "n_total": N,
            "n_hard": n_hard,
            "mean_random": df[perf_metric].mean(),
            "mean_hard": Y_hard,
            "delta_mean": deltas.mean(),
            "delta_std": deltas.std(ddof=1),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_one_sided": p_one_sided,
            "n_reps": n_reps,
            "model_name": model_name,
        })

    # Save output with model prefix
    prefix = f"{model_name}"

    deltas_df = pd.DataFrame(all_deltas)
    deltas_path = Path(output_dir) / f"{prefix}_hard_vs_random_deltas_all.csv"
    deltas_df.to_csv(deltas_path, index=False)
    logger.info(f"Saved Δ distributions → {deltas_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = Path(output_dir) / f"{prefix}_hard_vs_random_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Saved summary → {summary_path}")

    table = tabulate(summary_df, headers="keys", tablefmt="github", floatfmt=".4f")
    logger.info("\n=== MCQA Hard vs Random Monte-Carlo Summary ===\n" + table)


# -------------------------------
# CLI
# -------------------------------

def main(
    input_path: str,
    model_name: str,
    n_reps: int = 1000,
    top_p: float = 0.10,
    hdr_coverage: float = 0.38,
    control_for_lexical: bool = True,
    output_dir: str = "hard_vs_random_out",
):
    return hard_vs_random_analysis(
        input_path=input_path,
        model_name=model_name,
        n_reps=n_reps,
        top_p=top_p,
        hdr_coverage=hdr_coverage,
        control_for_lexical=control_for_lexical,
        output_dir=output_dir,
    )

if __name__ == "__main__":
    Fire(main)
