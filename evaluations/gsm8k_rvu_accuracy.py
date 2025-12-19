#!/usr/bin/env python3
"""
Monte-Carlo test for GSM8K:
Top-p syntactically hardest questions vs. random subsets.

Produces:
    {model_name}_hard_vs_random_deltas_all.csv
    {model_name}_hard_vs_random_summary.csv
"""

import json
import os
import re
from pathlib import Path
from typing import Union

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
# Answer Extraction (GSM8K)
# -------------------------------

def extract_answer(text: str):
    """Extract final numeric answer from GSM8K-style text."""
    if not text:
        return None
    try:
        match = re.search(r"Answer:\s*\$?([\d,]+\.?\d*)", text)
        if match:
            return float(match.group(1).replace(",", ""))
        nums = re.findall(r"\$?([\d,]+\.?\d*)", text)
        if nums:
            return float(nums[-1].replace(",", ""))
    except Exception as e:
        logger.error(f"Answer extraction failed:\n{text}\n{e}")
    return None


def compute_accuracy(records):
    """Attach binary accuracy to each record."""
    for rec in records:
        pred = extract_answer(rec.get("model_response", ""))
        gold = extract_answer(rec.get("answer", ""))
        rec["accuracy"] = float(pred is not None and pred == gold)
    return records


# -------------------------------
# Complexity + Lexical Metrics
# -------------------------------

def compute_dlt_core(text: str) -> float:
    return compute_dlt_complexity_normalized(text, full=False)["total"]

def compute_dlt_full(text: str) -> float:
    return compute_dlt_complexity_normalized(text, full=True)["total"]

def safe_compute(func, text, default=0.0):
    try:
        return float(func(text))
    except Exception:
        return default

def compute_all_metrics(text: str, model_name: str = None) -> dict:
    metrics = {
        "dlt_core": safe_compute(compute_dlt_core, text),
        "dlt_full": safe_compute(compute_dlt_full, text),
        "tunit_len": safe_compute(compute_mean_tunit_length, text),
        "mdl": safe_compute(compute_mean_dependency_length, text),
        "sub_clause": safe_compute(count_subordinate_clauses, text),
    }
    metrics["length"] = (
        safe_compute(lambda t: compute_tokenizer_length(t, model_name), text)
        if model_name else
        len(text.split())
    )
    return metrics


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


def get_hdr_mask(series: pd.Series, coverage: float):
    series = series.dropna()
    kde = gaussian_kde(series)
    dens = kde(series)
    thresh = np.quantile(dens, 1 - coverage)
    return pd.Series(dens >= thresh, index=series.index)


# -------------------------------
# IO
# -------------------------------

def load_json(path: Union[str, Path]):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------------
# Monte-Carlo Analysis
# -------------------------------

def hard_vs_random_analysis(
    dataset_path: str,
    model_answers_path: str,
    model_name: str,
    complexity_metrics=("dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"),
    top_p=0.10,
    n_reps=1000,
    hdr_coverage=1.0,
    control_for_lexical=False,
    output_dir="hard_vs_random_out",
    seed=0,
):

    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)

    dataset = load_json(dataset_path)
    answers = load_json(model_answers_path)

    ans_lookup = {x["id"]: x for x in answers}

    records = []
    for item in dataset:
        qid = item["id"]
        if qid not in ans_lookup:
            continue
        records.append({
            "id": qid,
            "question": item["question"],
            "answer": item["gold_answer"],
            "model_response": ans_lookup[qid].get("model_response", ""),
        })

    records = compute_accuracy(records)

    rows = []
    for rec in tqdm(records, desc="Computing complexity"):
        text = rec["question"]
        row = dict(rec)
        row.update(compute_all_metrics(text, model_name))
        row.update(compute_lexical_complexity(text))
        rows.append(row)

    df = pd.DataFrame(rows)

    if control_for_lexical:
        mask = (
            get_hdr_mask(df["lex_ttr"], hdr_coverage)
            & get_hdr_mask(df["avg_word_len"], hdr_coverage)
            & get_hdr_mask(df["lex_density"], hdr_coverage)
        )
        df = df[mask].reset_index(drop=True)
        logger.info(f"After lexical HDR control: {len(df)} examples")

    summary, deltas_all = [], []

    for metric in complexity_metrics:
        if metric not in df or df[metric].nunique() < 2:
            continue

        df_sorted = df.sort_values(metric, ascending=False)
        n_hard = int(np.ceil(top_p * len(df)))
        hard_df = df_sorted.head(n_hard)

        Y_hard = hard_df["accuracy"].mean()

        deltas = []
        for r in range(n_reps):
            rand_df = df.sample(n=n_hard, replace=False, random_state=rng.integers(1e9))
            delta = rand_df["accuracy"].mean() - Y_hard
            deltas.append(delta)
            deltas_all.append({
                "complexity_metric": metric,
                "perf_metric": "accuracy",
                "rep": r,
                "delta": delta,
                "model_name": model_name,
            })

        deltas = np.array(deltas)
        p_one_sided = (1 + (deltas <= 0).sum()) / (len(deltas) + 1)
        ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])

        summary.append({
            "complexity_metric": metric,
            "perf_metric": "accuracy",
            "n_total": len(df),
            "n_hard": n_hard,
            "mean_random": df["accuracy"].mean(),
            "mean_hard": Y_hard,
            "delta_mean": deltas.mean(),
            "delta_std": deltas.std(ddof=1),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_one_sided": p_one_sided,
            "n_reps": n_reps,
            "model_name": model_name,
        })

    prefix = model_name
    pd.DataFrame(deltas_all).to_csv(
        Path(output_dir) / f"{prefix}_hard_vs_random_deltas_all.csv",
        index=False,
    )
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        Path(output_dir) / f"{prefix}_hard_vs_random_summary.csv",
        index=False,
    )

    logger.info(
        "\n=== GSM8K Hard vs Random Monte-Carlo Summary ===\n"
        + tabulate(summary_df, headers="keys", tablefmt="github", floatfmt=".4f")
    )


# -------------------------------
# CLI
# -------------------------------

def main(
    dataset_path: str,
    model_answers_path: str,
    model_name: str,
    top_p: float = 0.10,
    n_reps: int = 1000,
    hdr_coverage: float = 1.0,
    control_for_lexical: bool = False,
    output_dir: str = "hard_vs_random_out",
):
    hard_vs_random_analysis(
        dataset_path=dataset_path,
        model_answers_path=model_answers_path,
        model_name=model_name,
        top_p=top_p,
        n_reps=n_reps,
        hdr_coverage=hdr_coverage,
        control_for_lexical=control_for_lexical,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    Fire(main)
