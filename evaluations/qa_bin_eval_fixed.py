#!/usr/bin/env python3
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Union
from tqdm import tqdm
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from fire import Fire
from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from complexity_metrics.lexical_complexity import compute_lexical_complexity
import evaluate


logger = CustomLogger(__name__)


def compute_dlt_core(text: str) -> float:
    """Compute DLT-Core: storage + integration only."""
    return compute_dlt_complexity_normalized(text, full=False)["total"]


def compute_dlt_full(text: str) -> float:
    """Compute DLT-Full: storage + integration + discourse cost."""
    return compute_dlt_complexity_normalized(text, full=True)["total"]

def compute_dlt_storage(text: str) -> float:
    """Compute just the storage cost of the dlt metric"""
    return compute_dlt_complexity_normalized(text, full=False)["normalized_storage"]

def compute_dlt_integration(text: str) -> float:
    """Compute just the integration cost of the dlt metric"""
    return compute_dlt_complexity_normalized(text, full=False)["normalized_integration"]

def compute_dlt_discourse(text: str) -> float:
    """Compute just the discourse cost from the dlt score"""
    return compute_dlt_complexity_normalized(text, full=False)["discourse"]

def get_dlt_dict(text: str) -> float:
    """Get the dict of dlt values to combine later"""
    return compute_dlt_complexity_normalized(text, full=False)


def safe_compute(func, text: str, key: str, default: float = 0.0) -> float:
    """Helper to safely compute a metric with logging."""
    try:
        return float(func(text))
    except Exception as e:
        logger.error(f"{key} failed on: {text[:80]}... ({e})")
        return default
    
def safe_compute_dlt(func, text: str, key: str, default: dict = {}) -> dict:
    """Helper to safely compute a metric with logging."""
    try:
        return func(text)
    except Exception as e:
        logger.error(f"{key} failed on: {text[:80]}... ({e})")
        return default


def compute_all_metrics(text: str, just_dlt:bool) -> dict:

    dlt_dict = safe_compute_dlt(get_dlt_dict, text, "DLT_Dict")
    dlt_core_val = dlt_dict["total"]
    dlt_full_val = dlt_dict["total"] + dlt_dict["discourse"]
    dlt_storage_val = dlt_dict["normalized_storage"]
    dlt_integration_val = dlt_dict["normalized_integration"]
    dlt_discourse_val = dlt_dict["discourse"]

    lexical_complexity_dict = compute_lexical_complexity(text, freq_weight=0.0, len_weight=1.0, syllable_weight=0.0)
    lexical_complexity_avg = lexical_complexity_dict["avg_complexity"]
    lexical_complexity_max = lexical_complexity_dict["max_complexity"]

    
    """Compute dependency-based syntactic complexity metrics for a single sentence."""

    if just_dlt:
        return {
            "dlt_core": dlt_core_val,
            "dlt_full": dlt_full_val,
            "dlt_storage": dlt_storage_val,
            "dlt_integration": dlt_integration_val,
            "dlt_discourse": dlt_discourse_val,
            "lexical_complexity_avg": lexical_complexity_avg,
            "lexical_complexity_max": lexical_complexity_max
         }

    else:
        return {
            "dlt_core": dlt_core_val,
            "dlt_full": dlt_full_val,
            "dlt_storage": dlt_storage_val,
            "dlt_integration": dlt_integration_val,
            "dlt_discourse": dlt_discourse_val,
            "tunit_len": safe_compute(compute_mean_tunit_length, text, "T-unit length"),
            "mdl": safe_compute(compute_mean_dependency_length, text, "MDL"),
            "sub_clause": safe_compute(count_subordinate_clauses, text, "Subordinate Clauses"),
            "length": safe_compute(lambda t: len(t.split(" ")), text, "Length"),
            "lexical_complexity_avg": lexical_complexity_avg,
            "lexical_complexity_max": lexical_complexity_max
        }


def cut_and_sample(df: pd.DataFrame, metric: str, n_bins: int, seed: int = 42) -> pd.DataFrame:
    """
    Bin values with equal-width bins (pd.cut), then sample an equal number
    of examples from each bin. Sample size = min bin size across bins.
    """
    df = df.copy()
    # Equal-width binning
    df["bin"] = pd.cut(df[metric], bins=n_bins, labels=False, include_lowest=True)

    # Drop rows without bin assignment
    df = df.dropna(subset=["bin"])
    df["bin"] = df["bin"].astype(int)

    # Compute per-bin counts
    bin_counts = df["bin"].value_counts()
    min_size = bin_counts.min()

    if min_size == 0:
        logger.warning(f"Metric '{metric}': one or more bins empty, skipping.")
        return pd.DataFrame()

    # Balanced sampling
    sampled = []
    for b in sorted(df["bin"].unique()):
        bin_df = df[df["bin"] == b]
        sampled.append(bin_df.sample(n=min_size, random_state=seed))
    out = pd.concat(sampled, ignore_index=True)

    logger.info(f"Metric '{metric}': {len(out)} samples ({min_size} per bin × {n_bins} bins).")
    return out


def cut_only(df: pd.DataFrame, metric: str, n_bins: int) -> pd.DataFrame:
    """
    Bin values with equal-width bins (pd.cut), keep all samples.
    """
    df = df.copy()
    # Equal-width binning
    df["bin"] = pd.cut(df[metric], bins=n_bins, labels=False, include_lowest=True)

    # Drop rows without bin assignment
    df = df.dropna(subset=["bin"])
    df["bin"] = df["bin"].astype(int)

    logger.info(
        f"Metric '{metric}': {len(df)} total samples across {df['bin'].nunique()} bins "
        f"(bin counts: {df['bin'].value_counts().sort_index().to_dict()})"
    )
    return df


def load_records(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Load a list of records from JSON or JSONL.
    Each record must contain: id, question/context (configurable), gold_answer, model_response.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        # JSON array
        if first == "[":
            data = json.load(f)
        else:
            # JSONL
            data = [json.loads(line) for line in f if line.strip()]
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON array or JSONL with one JSON object per line.")
    return data


def normalize_text(s: str) -> str:
    return " ".join(s.strip().split()).lower()


def is_correct(model_response: str, gold: Union[str, List[str]]) -> bool:
    """
    Exact-match accuracy (case/whitespace-insensitive).
    gold can be a string or a list of strings.
    """
    if model_response is None:
        return False
    mr = normalize_text(str(model_response))
    if isinstance(gold, list):
        return any(mr == normalize_text(str(g)) for g in gold)
    return mr == normalize_text(str(gold))

def is_correct_f1(model_response:str, gold: Union[str, List[str]]) -> float:

    if model_response is None:
        return 0.0
    
    else:
        mr_normalized = normalize_text(str(model_response)).split(" ")

        if not isinstance(gold, list):
            gold_normalized = normalize_text(str(gold)).split(" ")

        else:
            #get the list of words in the multi-word string
            gold_normalized = []

            for item in gold:
                item_list = item.strip().split(" ") #deals with lists with multiple strings and string elements with multiple words in them
                gold_normalized += item_list

            gold_normalized = [normalize_text(g) for g in gold_normalized] #normalize

        index_dict = {}

        #get unique indices for words
        index = 0
        for word_mr in mr_normalized:

            if word_mr not in index_dict.keys():
                index_dict[word_mr] = index
                index += 1

        for word_gt in gold_normalized:

            if word_gt not in index_dict.keys():
                index_dict[word_gt] = index
                index += 1

        predictions = [index_dict[mr] for mr in mr_normalized]
        num_preds = len(predictions)
        references = [index_dict[gt] for gt in gold_normalized]
        num_refs = len(references)

        if num_preds != num_refs:
            diff = abs(num_preds - num_refs)
            new_max_idx = max(predictions + references) + 1 #get max index so we can add one to it to get a spaceholder token
            new_max_idx_list = [new_max_idx for i in range(diff)]

            if num_refs < num_preds:
                references += new_max_idx_list

            elif num_refs > num_preds:
                predictions += new_max_idx_list

            else:
                raise ValueError("The lengths of the two lists should be different.")
            
        assert len(predictions) == len(references)
        
        #https://huggingface.co/spaces/evaluate-metric/f1
        f1_metric = evaluate.load("f1")
        avg_f1 = f1_metric.compute(predictions=predictions, references=references, average="macro")["f1"]
        
        return avg_f1


def quantile_bins(series: pd.Series, n_bins: int) -> pd.Series:
    """
    Quantile binning with stable labels 1..n_bins.
    If there are too many ties/duplicates, pandas.qcut may fail; fallback to rank-based bins.
    """
    try:
        return pd.qcut(series, q=n_bins, labels=False, duplicates="drop") + 1
    except ValueError:
        # Fallback: rank then qcut on the rank
        ranks = series.rank(method="average")
        return pd.qcut(ranks, q=n_bins, labels=False, duplicates="drop") + 1
    

def plot_results(rows:list,
                 eval_type:str,
                 eval_type_description:str,
                 n_bins:int, output_dir:str,
                 csv_filename:str, text_field:str,
                 title:str,
                 plot_filename:str,
                 metric_names:list,
                 auto_ylim:bool=True):
    
    df = pd.DataFrame(rows)

    # Create quantile bins PER METRIC
    long_frames = []
    for m in metric_names:
        # Skip degenerate metric (all equal)
        if df[m].nunique(dropna=True) <= 1:
            logger.warning(f"Metric '{m}' is constant; skipping binning.")
            continue
        # bins = quantile_bins(df[m], n_bins=n_bins)
        #sampled = cut_only(df[["id", eval_type, m]].copy(), m, n_bins=n_bins)
        sampled = cut_and_sample(df[["id", eval_type, m]].copy(), m, n_bins=n_bins)
        sampled["metric"] = m
        long_frames.append(sampled)

    if not long_frames:
        raise RuntimeError("All metrics were degenerate; no bins to evaluate.")

    long_df = pd.concat(long_frames, ignore_index=True)


    # Aggregate accuracy + variability per (metric, bin)
    agg = (
        long_df.groupby(["metric", "bin"])
        .agg(
            n=(eval_type, "size"),
            accuracy=(eval_type, "mean"),
            std_accuracy=(eval_type, "std"),
        )
        .reset_index()
    )
    agg["sem_accuracy"] = agg["std_accuracy"] / agg["n"]**0.5
    agg = agg.sort_values(by=["metric", "bin"]).reset_index(drop=True)


    # Save CSV
    csv_path = Path(output_dir) / csv_filename
    agg.to_csv(csv_path, index=False)
    logger.info(f"Saved bin stats to {csv_path}")

    # Plot with error bands (SEM)
    sns.set(style="whitegrid")
    plt.figure(figsize=(10, 6))

    
    for metric, sub in agg.groupby("metric"):
        x = sub["bin"]
        y = sub["accuracy"]
        err = sub["sem_accuracy"]

        plt.plot(x, y, marker=None, label=metric)
        plt.fill_between(x, y - err, y + err, alpha=0.2)

    plt.xlabel(f"Complexity Bin (1 = lowest {text_field} complexity)")
    plt.ylabel(eval_type_description)
    plt.title(title)
    plt.xticks(sorted(agg["bin"].unique()))

    if auto_ylim:
        # Adaptive y-limits with small margin
        y_min, y_max = agg["accuracy"].min(), agg["accuracy"].max()
        margin = 0.05 * (y_max - y_min) if y_max > y_min else 0.05
        plt.ylim(max(0.0, y_min - margin), min(1.0, y_max + margin))
    else:
        # Default fixed [0,1]
        plt.ylim(0.0, 1.0)

    plt.legend(title="Metric", loc="best")
    plt.tight_layout()
    plot_path_pdf = Path(output_dir) / plot_filename
    plot_path_png = Path(output_dir) / plot_filename.replace(".pdf", "_LC_0_1_0.png")
    plot_path_svg =Path(output_dir) / plot_filename.replace(".pdf", "_LC_0_1_0.svg")
    plt.savefig(plot_path_pdf, format="pdf", 
                bbox_inches="tight", transparent=True)
    plt.savefig(plot_path_png, format="png", 
                bbox_inches="tight")
    plt.savefig(plot_path_svg, format="svg", 
                bbox_inches="tight")
    logger.info(f"Saved plot to {plot_path_pdf}")

    # Also log a quick table
    logger.info("\n=== Accuracy by Metric & Bin (± SEM) ===")
    logger.info(agg.to_string(index=False))


def evaluate_per_bin(
    input_path: str,
    model_name:str,
    output_dir: str = "bin_eval_out",
    text_field: str = "question",
    n_bins: int = 10,
    plot_filename: str = "f1_score_by_complexity_bins.pdf",
    csv_filename: str = "bin_stats.csv",
    title: str = "Accuracy vs. Complexity (Equal-Width Bins)",
    dataset: str= "",
    palette: str = "deep",
    just_dlt:bool=False,
    auto_ylim:bool=True,
):
    """
    Evaluate accuracy per complexity bin for each metric and save a CSV + seaborn plot.

    Args:
      input_path: Path to JSON/JSONL with fields: id, <text_field>, gold_answer, model_response
      output_dir: Directory to write CSV and plot
      text_field: Which field to compute complexity on ("question" or "context")
      n_bins: Number of quantile bins
      plot_filename: Output PDF name
      csv_filename: Output CSV name
      title: Plot title
      palette: seaborn palette name
    """
    #os.makedirs(output_dir + "_" + model_name, exist_ok=True)
    records = load_records(input_path)

    rows = []
    for rec in tqdm(records, desc="Evaluating LLM Responses"):
        text = rec.get(text_field, "")
        metrics = compute_all_metrics(text, just_dlt)
        gold = rec.get("gold_answer", "")
        pred = rec.get("model_response", "")
        acc = is_correct(pred, gold) #
        f1 = is_correct_f1(pred, gold)
        base = {
            "id": rec.get("id", None),
            "text_field": text_field,
            "gold": gold,
            "pred": pred,
            "correct": int(acc),
            "f1_score": f1,
        }
        base.update(metrics)
        rows.append(base)

    if just_dlt:
        metric_names = [
            "dlt_core", "dlt_full", "dlt_storage",
            "dlt_integration", "dlt_discourse",
            "lexical_complexity_avg", "lexical_complexity_max"
        ]
        suffix = "_DLT"
    else:
        metric_names = [
            "dlt_core", "dlt_full", "dlt_storage", "dlt_integration",
            "dlt_discourse", "tunit_len", "mdl", "sub_clause", "length",
            "lexical_complexity_avg", "lexical_complexity_max"
        ]
        suffix = ""

    # Define common plot targets
    tasks = [
        ("correct", "Accuracy", "accuracy_by_complexity_bins"),
        ("f1_score", "F1 Score", "f1_score_by_complexity_bins"),
    ]

    for eval_type, eval_desc, base_name in tasks:
        csv_filename = f"{model_name}_bin_stats_{eval_type}{suffix}_{n_bins}_bins.csv"
        title_cur = f"{title} {eval_desc} vs. Complexity (Equal-Width Bins): {dataset}"
        plot_filename = f"{model_name}_{base_name}{suffix}_{n_bins}_bins.pdf"

        plot_results(
            rows,
            eval_type,
            eval_desc,
            n_bins,
            output_dir,
            csv_filename,
            text_field,
            title_cur,
            plot_filename,
            metric_names,
            auto_ylim=auto_ylim,
        )


def main(
    input_path: str,
    model_name :str,
    output_dir: str = "bin_eval_out",
    text_field: str = "sentence",
    n_bins: int = 10,
    title: str = None,
    dataset: str = "",
    palette: str = "deep",
    just_dlt: bool = False,
    auto_ylim:bool=True,
):
    """
    CLI entry that forwards to evaluate_per_bin with some defaults.
    """
    if title is None:
        title = f"Accuracy vs. {text_field.capitalize()} Complexity (Quantile Bins)"
    return evaluate_per_bin(
        input_path=input_path,
        model_name=model_name,
        output_dir=output_dir,
        text_field=text_field,
        n_bins=int(n_bins),
        title=title,
        dataset=dataset,
        palette=palette,
        just_dlt=just_dlt,
        auto_ylim=auto_ylim,
    )


if __name__ == "__main__":
    Fire(main)
