#!/usr/bin/env python3
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Union

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from fire import Fire
from spacy.lang.en.stop_words import STOP_WORDS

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
        "length": safe_compute(lambda t: len(t.split()), text, "Length"),
    }

# -----------------------
# Lexical complexity helpers
# -----------------------

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def tokenize_words(text: str):
    return _WORD_RE.findall(text)

def compute_lexical_complexity(text: str) -> dict:
    tokens = tokenize_words(text)
    if not tokens:
        return {"lex_ttr": 0.0, "lex_density": 0.0, "avg_word_len": 0.0}

    # type-token ratio
    ttr = len(set(t.lower() for t in tokens)) / len(tokens)
    # lexical density = ratio of non-stopwords to total
    content = [t for t in tokens if t.lower() not in STOP_WORDS]
    density = len(content) / len(tokens)
    # average word length
    avg_len = np.mean([len(t) for t in tokens])

    return {"lex_ttr": ttr, "lex_density": density, "avg_word_len": avg_len}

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
# Plot Surprisal vs Complexity (with optional lexical control)
# -----------------------

def plot_surprisal_vs_complexity(
    input_path: str,
    output_path: str = "surprisal_vs_complexity_grid.pdf",
    text_field: str = "question",
    control_for_lexical: bool = True,
):
    records = load_records(input_path)

    rows = []
    for rec in tqdm(records, desc="Computing metrics"):
        text = rec.get(text_field, "")
        syntactic = compute_all_metrics(text)
        lexical = compute_lexical_complexity(text)
        base = {
            "id": rec.get("id", None),
            "surprisal": float(rec.get("surprisal", 0.0)),
        }
        base.update(syntactic)
        base.update(lexical)
        rows.append(base)

    df = pd.DataFrame(rows)

    if control_for_lexical: # TODO: Caroline
        # Keep items within middle quartiles for TTR and average word length
        q_low_ttr, q_high_ttr = df["lex_ttr"].quantile([0.25, 0.75])
        q_low_len, q_high_len = df["avg_word_len"].quantile([0.25, 0.75])
        mask = (
            df["lex_ttr"].between(q_low_ttr, q_high_ttr)
            & df["avg_word_len"].between(q_low_len, q_high_len)
        )
        df = df[mask].reset_index(drop=True)
        logger.info(
            f"Lexical control applied: retained {len(df)} samples "
            f"({mask.mean() * 100:.2f}% of total)"
        )

    metric_names = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]

    sns.set(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, m in enumerate(metric_names):
        ax = axes[i]
        sns.scatterplot(data=df, x=m, y="surprisal", alpha=0.4, ax=ax)
        sns.regplot(data=df, x=m, y="surprisal", scatter=False, color="red", ax=ax)
        title_suffix = " (lex-controlled)" if control_for_lexical else ""
        ax.set_title(f"Surprisal vs {m}{title_suffix}")
        ax.set_xlabel(m)
        ax.set_ylabel("Surprisal")

    plt.tight_layout()
    plt.savefig(output_path, format="pdf", bbox_inches="tight", transparent=True)
    logger.info(f"Saved plot to {output_path}")

# -----------------------
# CLI
# -----------------------

def main(
    input_path: str,
    output_path: str = "surprisal_vs_complexity_grid.pdf",
    control_for_lexical: bool = True,
):
    return plot_surprisal_vs_complexity(
        input_path=input_path,
        output_path=output_path,
        control_for_lexical=control_for_lexical,
    )

if __name__ == "__main__":
    Fire(main)
