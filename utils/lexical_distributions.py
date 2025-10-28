#!/usr/bin/env python3
"""
Plot lexical complexity distributions with HDR shading.
Example:
    python plot_lexical_hdr.py --input_path data/quoref/eval.json --hdr_coverage 0.38
"""
import json
import re
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List, Union

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from fire import Fire
from spacy.lang.en.stop_words import STOP_WORDS
from scipy.stats import gaussian_kde

from utils.logger import CustomLogger

logger = CustomLogger(__name__)

# ------------------------------------------------------------
# Lexical helpers
# ------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def tokenize_words(text: str):
    return _WORD_RE.findall(text)

def compute_lexical_complexity(text: str, freq_dict: Dict[str, float] = None) -> dict:
    """Compute TTR, lexical density, avg word length, and avg log freq."""
    tokens = tokenize_words(text)
    if not tokens:
        return {"lex_ttr": 0.0, "lex_density": 0.0, "avg_word_len": 0.0}

    ttr = len(set(t.lower() for t in tokens)) / len(tokens)
    content = [t for t in tokens if t.lower() not in STOP_WORDS]
    density = len(content) / len(tokens)
    avg_len = np.mean([len(t) for t in tokens])
    return {"lex_ttr": ttr, "lex_density": density, "avg_word_len": avg_len}

# ------------------------------------------------------------
# HDR helper
# ------------------------------------------------------------

def get_hdr_bounds(series: pd.Series, coverage: float = 0.38):
    """Compute numeric bounds of the high-density region (HDR)."""
    s = series.dropna()
    kde = gaussian_kde(s)
    densities = kde(s)
    threshold = np.quantile(densities, 1 - coverage)
    mask = densities >= threshold
    hdr_min, hdr_max = s[mask].min(), s[mask].max()
    logger.info(
        f"{series.name}: HDR({coverage*100:.0f}%) = [{hdr_min:.3f}, {hdr_max:.3f}] "
        f"retaining {mask.mean()*100:.2f}% of samples"
    )
    return hdr_min, hdr_max

# ------------------------------------------------------------
# Data loader
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# Plot function
# ------------------------------------------------------------

def plot_lexical_hdr_distributions(
    input_path: str,
    output_path: str = "lexical_hdr_distributions.pdf",
    text_field: str = "question",
    hdr_coverage: float = 0.38,
):
    """Plot lexical metric distributions and shade HDR regions."""
    records = load_records(input_path)
    logger.info(f"Loaded {len(records)} records from {input_path}")

    # Compute lexical metrics for each text
    rows = []
    for rec in records:
        text = rec.get(text_field, "")
        rows.append(compute_lexical_complexity(text))
    df = pd.DataFrame(rows)

    metrics = ["lex_ttr", "lex_density", "avg_word_len"]
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
    axes = axes.flatten()

    for ax, m in zip(axes, metrics):
        s = df[m].dropna()
        hdr_min, hdr_max = get_hdr_bounds(s, coverage=hdr_coverage)

        sns.histplot(s, bins=30, stat="density", color="steelblue", alpha=0.3, ax=ax)
        sns.kdeplot(s, fill=False, color="blue", lw=2, ax=ax)

        mean_val = s.mean()
        ax.axvline(mean_val, color="red", linestyle="--", lw=1.5, label="Mean")
        ax.axvspan(hdr_min, hdr_max, color="orange", alpha=0.25, label=f"HDR ({int(hdr_coverage*100)}%)")

        ax.set_title(f"{m} distribution")
        ax.set_xlabel(m)
        ax.set_ylabel("Density")
        ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, format="pdf", bbox_inches="tight", transparent=True)
    logger.info(f"Saved HDR lexical distributions to {output_path}")

# ------------------------------------------------------------
# CLI entry
# ------------------------------------------------------------

def main(input_path: str, output_path: str = None, hdr_coverage: float = 0.38):
    if output_path is None:
        output_path = Path(input_path).with_suffix(".lex_hdr.pdf")
    plot_lexical_hdr_distributions(input_path, output_path, hdr_coverage=hdr_coverage)

if __name__ == "__main__":
    Fire(main)
