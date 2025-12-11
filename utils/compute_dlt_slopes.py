#!/usr/bin/env python3
"""
Compute slopes/intercepts for Base vs Instruct on syntactic metrics,
AND generate slope plots (same style as HDR script) BUT WITHOUT HDR FILTERING.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from fire import Fire
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
import re

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from complexity_metrics.tokenizer_length import compute_tokenizer_length
from spacy.lang.en.stop_words import STOP_WORDS

logger = CustomLogger(__name__).logger


# ------------------------------------------------
# LOADING
# ------------------------------------------------
def load_records(path):
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------
# SYNTACTIC + LEXICAL METRICS
# ------------------------------------------------
def compute_syntactic_metrics(text, model_name):
    try:
        dlt_core = compute_dlt_complexity_normalized(text, full=False)["total"]
    except:
        dlt_core = 0.0

    try:
        dlt_full = compute_dlt_complexity_normalized(text, full=True)["total"]
    except:
        dlt_full = 0.0

    try:
        tunit = compute_mean_tunit_length(text)
    except:
        tunit = 0.0

    try:
        mdl = compute_mean_dependency_length(text)
    except:
        mdl = 0.0

    try:
        subc = count_subordinate_clauses(text)
    except:
        subc = 0.0

    try:
        length = compute_tokenizer_length(text, model_name)
    except:
        length = len(text.split())

    return {
        "dlt_core": dlt_core,
        "dlt_full": dlt_full,
        "tunit_len": tunit,
        "mdl": mdl,
        "sub_clause": subc,
        "length": length,
    }


_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def tokenize_words(text):
    return _WORD_RE.findall(text)


def compute_lexical_metrics(text):
    tokens = tokenize_words(text)
    if not tokens:
        return {"lex_ttr": 0., "lex_density": 0., "avg_word_len": 0.}

    ttr = len(set(t.lower() for t in tokens)) / len(tokens)
    content = [t for t in tokens if t.lower() not in STOP_WORDS]
    density = len(content) / len(tokens)
    avg_len = np.mean([len(t) for t in tokens])

    return {
        "lex_ttr": ttr,
        "lex_density": density,
        "avg_word_len": avg_len,
    }


# ------------------------------------------------
# MAIN
# ------------------------------------------------
def compute_slopes_and_plots(
    base_json: str,
    instruct_json: str,
    model_name: str,
    output_csv: str = "base_instruct_slopes.csv",
    output_dir: str = "plots_no_hdr"
):

    # -----------------------------
    # LOAD + MERGE
    # -----------------------------
    logger.info("Loading base + instruct…")
    base = load_records(base_json)
    inst = load_records(instruct_json)

    base_map = {r["id"]: r for r in base}
    inst_map = {r["id"]: r for r in inst}

    ids = sorted(set(base_map) & set(inst_map))
    logger.info(f"Overlapping IDs: {len(ids)}")

    rows = []
    logger.info("Computing syntactic + lexical metrics…")

    for _id in tqdm(ids, ncols=80):
        b = base_map[_id]
        i = inst_map[_id]

        qtext = b.get("question") or i.get("question")
        syn = compute_syntactic_metrics(qtext, model_name)
        lex = compute_lexical_metrics(qtext)

        rows.append({
            "id": _id,
            "question": qtext,
            "surprisal_base": float(b.get("surprisal", 0.0)),
            "surprisal_instruct": float(i.get("surprisal", 0.0)),
            **syn,
            **lex,
        })

    df = pd.DataFrame(rows)

    # -----------------------------
    # COMPUTE SLOPES
    # -----------------------------
    metrics = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]
    out_rows = []

    for metric in metrics:
        x = df[metric]

        b_slope, b_intercept = np.polyfit(x, df["surprisal_base"], 1)
        i_slope, i_intercept = np.polyfit(x, df["surprisal_instruct"], 1)

        out_rows.append({
            "model": model_name,
            "metric": metric,
            "condition": "base",
            "slope": b_slope,
            "intercept": b_intercept,
        })
        out_rows.append({
            "model": model_name,
            "metric": metric,
            "condition": "instruct",
            "slope": i_slope,
            "intercept": i_intercept,
        })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(output_csv, index=False)
    logger.info(f"[✓] Saved slope summary → {output_csv}")


    # -----------------------------
    # PLOTTING (NO HDR)
    # -----------------------------
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)

    def make_plot(metric_name, save_name):

        plt.figure(figsize=(6, 4))

        sns.regplot(
            data=df,
            x=metric_name,
            y="surprisal_base",
            scatter_kws={"alpha": 0.4, "color": "C0"},
            line_kws={"color": "C0"},
        )
        sns.regplot(
            data=df,
            x=metric_name,
            y="surprisal_instruct",
            scatter_kws={"alpha": 0.4, "color": "C1"},
            line_kws={"color": "C1"},
        )

        b_slope, _ = np.polyfit(df[metric_name], df["surprisal_base"], 1)
        i_slope, _ = np.polyfit(df[metric_name], df["surprisal_instruct"], 1)

        plt.text(0.02, 0.98, f"Base slope = {b_slope:.4f}",
                 transform=plt.gca().transAxes, fontsize=12, color="C0", va="top")
        plt.text(0.02, 0.90, f"Instruct slope = {i_slope:.4f}",
                 transform=plt.gca().transAxes, fontsize=12, color="C1", va="top")

        plt.title(f"Slope Comparison — {metric_name}")
        plt.xlabel(metric_name)
        plt.ylabel("surprisal")

        out = out_dir / save_name
        plt.tight_layout()
        plt.savefig(out, transparent=True)
        plt.close()
        logger.info(f"[✓] Saved {out.name}")

    # Make individual plots
    make_plot("dlt_core", "dlt_core.pdf")
    make_plot("dlt_full", "dlt_full.pdf")

    # -----------------------------
    # SIDE-BY-SIDE
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, metric in zip(axes, ["dlt_core", "dlt_full"]):

        sns.regplot(
            data=df,
            x=metric,
            y="surprisal_base",
            scatter_kws={"alpha": 0.4, "color": "C0"},
            line_kws={"color": "C0"},
            ax=ax,
        )
        sns.regplot(
            data=df,
            x=metric,
            y="surprisal_instruct",
            scatter_kws={"alpha": 0.4, "color": "C1"},
            line_kws={"color": "C1"},
            ax=ax,
        )

        b_slope, _ = np.polyfit(df[metric], df["surprisal_base"], 1)
        i_slope, _ = np.polyfit(df[metric], df["surprisal_instruct"], 1)

        ax.text(0.02, 0.98, f"Base slope = {b_slope:.4f}",
                transform=ax.transAxes, fontsize=12, color="C0", va="top")
        ax.text(0.02, 0.90, f"Instruct slope = {i_slope:.4f}",
                transform=ax.transAxes, fontsize=12, color="C1", va="top")

        ax.set_title(f"Slope Comparison — {metric}")
        ax.set_xlabel(metric)
        ax.set_ylabel("surprisal")
        ax.legend([], [], frameon=False)

    plt.tight_layout()
    out = out_dir / "dlt_side_by_side.pdf"
    plt.savefig(out, transparent=True)
    plt.close()

    logger.info(f"[✓] Saved {out.name}")
    logger.info("Done.")

if __name__ == "__main__":
    Fire(compute_slopes_and_plots)
