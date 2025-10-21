#!/usr/bin/env python3
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Union
import re
import string

import numpy as np
import pandas as pd
from tqdm import tqdm
from fire import Fire
from tabulate import tabulate
from scipy.stats import ttest_rel, gaussian_kde
from spacy.lang.en.stop_words import STOP_WORDS

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from complexity_metrics.tokenizer_length import compute_tokenizer_length

logger = CustomLogger(__name__)

# -----------------------
# Complexity metrics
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
    """Compute syntactic complexity metrics (tokenizer-aware length optional)."""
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
        metrics["length"] = safe_compute(lambda t: len(t.split()), text, "Whitespace Length")

    return metrics

# -----------------------
# Lexical metrics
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
# HDR filtering
# -----------------------

def get_hdr_mask(series: pd.Series, coverage: float = 0.38) -> pd.Series:
    series = series.dropna()
    kde = gaussian_kde(series)
    densities = kde(series)
    threshold = np.quantile(densities, 1 - coverage)
    mask = densities >= threshold
    return pd.Series(mask, index=series.index)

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
    return data

# -----------------------
# Per-example F1/EM computation
# -----------------------

def normalize_text(s: str) -> str:
    """Lower text and remove punctuation, articles, and extra whitespace."""
    def remove_articles(text): return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text): return " ".join(text.split())
    def remove_punc(text): return "".join(ch for ch in text if ch not in set(string.punctuation))
    def lower(text): return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(ground_truth).split()
    common = set(pred_tokens) & set(gold_tokens)
    if len(common) == 0:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_text(prediction) == normalize_text(ground_truth))

def compute_scores(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute per-example F1 and EM scores."""
    for rec in records:
        preds = rec.get("model_response", "")
        golds = rec.get("gold_answer", [])
        if not golds:
            rec["f1"] = 0.0
            rec["exact_match"] = 0.0
            continue
        f1s = [f1_score(preds, g) for g in golds]
        ems = [exact_match_score(preds, g) for g in golds]
        rec["f1"] = max(f1s)
        rec["exact_match"] = max(ems)
    return records

# -----------------------
# R vs U Analysis
# -----------------------

def r_vs_u_analysis(
    input_path: str,
    metrics: List[str] = ["f1", "exact_match"],
    n_bins: int = 10,
    n_reps: int = 100,
    hdr_coverage: float = 0.38,
    control_for_lexical: bool = True,
    output_dir: str = "rvsu_out",
    model_name: str = None,
):
    os.makedirs(output_dir, exist_ok=True)
    records = load_records(input_path)
    records = compute_scores(records)

    rows = []
    for rec in tqdm(records, desc="Computing syntactic + lexical metrics"):
        text = rec.get("question", "")
        syntactic = compute_all_metrics(text, model_name=model_name)
        lexical = compute_lexical_complexity(text)
        base = {"id": rec.get("id")}
        base.update(rec)
        base.update(syntactic)
        base.update(lexical)
        rows.append(base)
    df = pd.DataFrame(rows)

    if control_for_lexical:
        logger.info(f"Applying lexical HDR control (coverage={hdr_coverage*100:.0f}%)...")
        mask_ttr = get_hdr_mask(df["lex_ttr"], coverage=hdr_coverage)
        mask_len = get_hdr_mask(df["avg_word_len"], coverage=hdr_coverage)
        mask_density = get_hdr_mask(df["lex_density"], coverage=hdr_coverage)
        mask = mask_ttr & mask_len & mask_density
        df = df[mask].reset_index(drop=True)
        logger.info(f"Retained {len(df)} samples after lexical control.")

    syntactic_metrics = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]

    for val_metric in metrics:
        results, all_diffs = [], []
        for m in syntactic_metrics:
            if df[m].nunique(dropna=True) <= 1:
                logger.error(f"Metric '{m}' is constant; skipping.")
                continue

            tmp = df[["id", val_metric, m]].dropna()
            tmp["bin"] = pd.cut(tmp[m], bins=n_bins, labels=False, include_lowest=True)
            bin_counts = tmp["bin"].value_counts().sort_index()
            min_bin_size = bin_counts.min()
            if min_bin_size < 2:
                logger.error(f"Metric '{m}': insufficient bin samples; skipping.")
                continue

            diffs = []
            for _ in range(n_reps):
                U_parts = [tmp[tmp["bin"] == b].sample(n=min_bin_size) for b in sorted(tmp["bin"].unique())]
                U_df = pd.concat(U_parts, ignore_index=True)
                total_size = len(U_df)
                R_df = tmp.sample(n=total_size)
                diff = R_df[val_metric].mean() - U_df[val_metric].mean()
                diffs.append(diff)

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
                p_val
            ])
            for i, d in enumerate(diffs):
                all_diffs.append({"metric": m, "rep": i, "diff": d})

        table = tabulate(
            results,
            headers=["Metric", "N(R=U)", "Reps", f"Mean Δ(R-U) {val_metric}", "Std Δ", "Cohen's d", "p-value"],
            tablefmt="github",
            floatfmt=".4f",
        )
        logger.info(f"\n=== R vs U Analysis for {val_metric} ===\n" + table)

        diffs_path = Path(output_dir) / f"rvsu_diffs_{val_metric}.csv"
        pd.DataFrame(all_diffs).to_csv(diffs_path, index=False)
        logger.info(f"Saved per-repetition diffs for {val_metric} to {diffs_path}")

# -----------------------
# CLI
# -----------------------

def main(
    input_path: str,
    n_bins: int = 10,
    n_reps: int = 100,
    hdr_coverage: float = 0.38,
    control_for_lexical: bool = True,
    output_dir: str = "rvsu_out",
    model_name: str = None,
):
    return r_vs_u_analysis(
        input_path=input_path,
        n_bins=n_bins,
        n_reps=n_reps,
        hdr_coverage=hdr_coverage,
        control_for_lexical=control_for_lexical,
        output_dir=output_dir,
        model_name=model_name,
    )

if __name__ == "__main__":
    Fire(main)
