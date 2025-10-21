#!/usr/bin/env python3
import json
import re
import math
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Union

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from fire import Fire
from spacy.lang.en.stop_words import STOP_WORDS
from scipy.stats import linregress, gaussian_kde
from tabulate import tabulate

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from complexity_metrics.tokenizer_length import compute_tokenizer_length

logger = CustomLogger(__name__)

# -----------------------
# Syntactic metric helpers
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
# Lexical complexity helpers
# -----------------------

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def tokenize_words(text: str):
    return _WORD_RE.findall(text)

def compute_lexical_complexity(text: str, freq_dict: Dict[str, float] = None) -> dict:
    """Compute lexical metrics including type-token ratio, lexical density, avg word length, and avg log frequency."""
    tokens = tokenize_words(text)
    if not tokens:
        return {"lex_ttr": 0.0, "lex_density": 0.0, "avg_word_len": 0.0, "avg_log_freq": 0.0}

    ttr = len(set(t.lower() for t in tokens)) / len(tokens)
    content = [t for t in tokens if t.lower() not in STOP_WORDS]
    density = len(content) / len(tokens)
    avg_len = np.mean([len(t) for t in tokens])

    if freq_dict:
        freqs = [freq_dict.get(t.lower(), 1e-8) for t in tokens]
        avg_log_freq = np.mean([-math.log10(f) for f in freqs])
    else:
        avg_log_freq = 0.0

    return {
        "lex_ttr": ttr,
        "lex_density": density,
        "avg_word_len": avg_len,
        "avg_log_freq": avg_log_freq,
    }

# -----------------------
# Load data
# -----------------------

def load_records(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load JSON or JSONL dataset."""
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
# HDR computation helpers
# -----------------------

def get_hdr_mask(series: pd.Series, coverage: float = 0.38) -> pd.Series:
    """Return boolean mask for samples within the High-Density Region (HDR)."""
    series = series.dropna()
    kde = gaussian_kde(series)
    densities = kde(series)
    threshold = np.quantile(densities, 1 - coverage)
    mask = densities >= threshold
    logger.info(
        f"HDR ({coverage*100:.0f}%) on {series.name}: density threshold={threshold:.4e}, "
        f"retained={mask.mean()*100:.2f}%"
    )
    return pd.Series(mask, index=series.index)

# -----------------------
# Unified plotting function
# -----------------------

def plot_metric_vs_complexity_compare(
    input_path: str,
    target_metric: str = "entropy",
    output_path: str = None,
    stats_path: str = None,
    text_field: str = "question",
    hdr_coverage: float = 0.38,
    model_name: str = None,
):
    """Compare before vs after lexical HDR control for a chosen metric (entropy or surprisal)."""

    if target_metric not in {"entropy", "surprisal"}:
        raise ValueError("target_metric must be 'entropy' or 'surprisal'")

    if output_path is None:
        output_path = f"{target_metric}_vs_complexity_compare.pdf"
    if stats_path is None:
        stats_path = f"{target_metric}_vs_complexity_compare_stats.csv"

    records = load_records(input_path)

    # -----------------------
    # Build corpus-level word frequency
    # -----------------------
    logger.info("Building corpus-level word frequency counts...")
    all_tokens = []
    for rec in records:
        text = rec.get(text_field, "")
        all_tokens.extend(tokenize_words(text.lower()))
    freq_counter = Counter(all_tokens)
    total_tokens = sum(freq_counter.values())
    freq_dict = {word: count / total_tokens for word, count in freq_counter.items()}
    logger.info(f"Computed frequencies for {len(freq_dict)} unique tokens.")

    # -----------------------
    # Compute syntactic + lexical metrics
    # -----------------------
    rows = []
    for rec in tqdm(records, desc=f"Computing metrics for {target_metric}"):
        text = rec.get(text_field, "")
        syntactic = compute_all_metrics(text, model_name=model_name)
        lexical = compute_lexical_complexity(text, freq_dict=freq_dict)
        base = {
            "id": rec.get("id", None),
            target_metric: float(rec.get(target_metric, 0.0)),
        }
        base.update(syntactic)
        base.update(lexical)
        rows.append(base)

    df = pd.DataFrame(rows)

    # -----------------------
    # HDR lexical filtering (includes avg_log_freq)
    # -----------------------
    mask_ttr = get_hdr_mask(df["lex_ttr"], coverage=hdr_coverage)
    mask_len = get_hdr_mask(df["avg_word_len"], coverage=hdr_coverage)
    mask_density = get_hdr_mask(df["lex_density"], coverage=hdr_coverage)
    mask_freq = get_hdr_mask(df["avg_log_freq"], coverage=hdr_coverage)
    mask = mask_ttr & mask_len & mask_density
    df_after = df[mask].reset_index(drop=True)
    retained = mask.mean() * 100
    logger.info(
        f"Lexical HDR control applied ({hdr_coverage*100:.0f}%): retained {len(df_after)} samples "
        f"({retained:.2f}% of total)"
    )

    # -----------------------
    # Regression + Plotting
    # -----------------------
    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]

    sns.set(style="whitegrid")
    n_metrics = len(metric_names)
    n_rows = int(np.ceil(n_metrics / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    stats_rows = []

    for i, m in enumerate(metric_names):
        ax = axes[i]
        sns.scatterplot(data=df, x=m, y=target_metric, alpha=0.3, color="steelblue", ax=ax)
        sns.scatterplot(data=df_after, x=m, y=target_metric, alpha=0.4, color="darkred", ax=ax)

        for cond_name, cond_df, color in [("Before", df, "blue"), ("After", df_after, "red")]:
            valid = cond_df[[m, target_metric]].dropna()
            if len(valid) > 2:
                slope, intercept, r_val, p_val, stderr = linregress(valid[m], valid[target_metric])
                sns.regplot(
                    data=valid,
                    x=m,
                    y=target_metric,
                    scatter=False,
                    color=color,
                    ax=ax,
                    line_kws={"linestyle": "--" if cond_name == "After" else "-"},
                )
                stats_rows.append({
                    "target_metric": target_metric,
                    "metric": m,
                    "condition": cond_name.lower(),
                    "n": len(valid),
                    "slope": slope,
                    "intercept": intercept,
                    "r": r_val,
                    "p": p_val,
                    "stderr": stderr,
                })
                logger.info(
                    f"{target_metric} | {m} ({cond_name}): slope={slope:.4f} | intercept={intercept:.4f} | "
                    f"r={r_val:.4f}, p={p_val:.4g}, stderr={stderr:.4f}"
                )

        ax.set_title(f"{target_metric.capitalize()} vs {m} (HDR {hdr_coverage*100:.0f}%)")
        ax.set_xlabel(m)
        ax.set_ylabel(target_metric.capitalize())

    for j in range(len(metric_names), len(axes)):
        fig.delaxes(axes[j])

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, format="pdf", bbox_inches="tight", transparent=True)
    logger.info(f"Saved comparison plot to {output_path}")

    # -----------------------
    # Save stats + Markdown summary
    # -----------------------
    if stats_rows:
        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(stats_path, index=False)
        logger.info(f"Saved regression stats to {stats_path}")

        table_data = []
        for row in stats_rows:
            sig_flag = "✅" if row["p"] < 0.05 else ""
            table_data.append([
                row["target_metric"], row["metric"], row["condition"],
                f"{row['slope']:.4f}", f"{row['r']:.4f}", f"{row['p']:.4g}",
                f"{row['stderr']:.4f}", sig_flag
            ])
        md_table = tabulate(
            table_data,
            headers=["Target", "Metric", "Condition", "Slope", "r", "p-value", "StdErr", "Sig"],
            tablefmt="github",
        )
        logger.info(f"\n=== Regression Summary ({target_metric.capitalize()} Before vs After HDR 38%) ===\n" + md_table)


# -----------------------
# CLI
# -----------------------

def main(
    input_path: str,
    target_metric: str = "entropy",
    output_path: str = None,
    stats_path: str = None,
    hdr_coverage: float = 0.38,
    model_name: str = None,
):
    return plot_metric_vs_complexity_compare(
        input_path=input_path,
        target_metric=target_metric,
        output_path=output_path,
        stats_path=stats_path,
        hdr_coverage=hdr_coverage,
        model_name=model_name,
    )

if __name__ == "__main__":
    Fire(main)
