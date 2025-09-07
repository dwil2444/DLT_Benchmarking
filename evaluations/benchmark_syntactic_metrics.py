import fire
import pandas as pd
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from datasets import load_dataset

# Import your custom metrics
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length

from utils.logger import CustomLogger

logger = CustomLogger(__name__)


def compute_dlt(text: str) -> float:
    return compute_dlt_complexity_normalized(text)["total"]


def compute_all_metrics(text: str) -> dict:
    """
    Compute stable dependency-based metrics for a single sentence.
    """
    results = {}
    try:
        results["dlt"] = compute_dlt(text)
    except Exception as e:
        logger.warning(f"DLT failed on: {text[:50]}... ({e})")
        results["dlt"] = 0.0

    try:
        results["tunit_len"] = compute_mean_tunit_length(text)
    except Exception as e:
        logger.warning(f"T-unit length failed on: {text[:50]}... ({e})")
        results["tunit_len"] = 0.0

    try:
        results["mdl"] = compute_mean_dependency_length(text)
    except Exception as e:
        logger.warning(f"MDL failed on: {text[:50]}... ({e})")
        results["mdl"] = 0.0

    try:
        results["length"] = len(text.split(" "))
    except Exception as e:
        logger.warning(f"Length failed on: {text[:50]}... ({e})")
        results["length"] = 0.0

    return results


def benchmark_dataset(
    dataset_name: str = "asset",
    split: str = "validation",
    plot_file: str = "metrics_correlation.pdf",
    output_csv: str = "metrics_results.csv",
    limit: int = None,
):
    """
    Benchmark multiple syntactic complexity metrics on a dataset.
    Computes Δ(metric) = source - average reference score .
    """
    dataset = load_dataset(dataset_name, split=split)
    if limit:
        dataset = dataset.select(range(limit))

    records = []
    logger.info(f"Processing {dataset_name}:{split} with {len(dataset)} examples...")

    for example in tqdm(dataset, desc="Computing metrics"):
        if "original" in example:
            src = example["original"]
            refs = example["simplifications"]
        elif "normal_sentence" in example:  # WikiAuto format
            src = example["normal_sentence"]
            refs = [example["simple_sentence"]]
        else:
            raise ValueError("Unsupported dataset format")

        # Source metrics
        src_metrics = compute_all_metrics(src)

        # Reference metrics
        ref_metrics_list = [compute_all_metrics(r) for r in refs]
        avg_ref_metrics = {
            k: sum(m[k] for m in ref_metrics_list) / len(ref_metrics_list)
            for k in src_metrics
        }

        # Deltas (source - reference avg)
        delta_metrics = {
            f"Δ {k}": src_metrics[k] - avg_ref_metrics[k]
            for k in src_metrics
        }


        record = {
            "source": src,
            **src_metrics,
            **avg_ref_metrics,
            **delta_metrics,
        }
        records.append(record)

    # Build DataFrame
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved metrics to {output_csv}")

    # === Summary stats for each metric ===
    for metric in ["dlt", "mdl", "tunit_len", "length"]:
        delta_col = f"Δ {metric}"
        mean_delta = df[delta_col].mean()
        median_delta = df[delta_col].median()
        pct_positive = (df[delta_col] > 0).mean() * 100
        logger.info(f"{metric.upper()} summary:")
        logger.info(f"  Mean Δ{metric.upper()}: {mean_delta:.2f}")
        logger.info(f"  Median Δ{metric.upper()}: {median_delta:.2f}")
        logger.info(f"  % of examples with Δ{metric.upper()} > 0: {pct_positive:.1f}%")

    # Correlation heatmap (deltas)
    delta_cols = [c for c in df.columns if c.startswith("Δ ")]
    corr = df[delta_cols].corr(method="spearman")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", 
                cmap="coolwarm", 
                center=0)
    plt.title(f"Pairwise Spearman correlation of Δ metrics ({dataset_name})")
    plt.tight_layout()
    plt.savefig(plot_file, 
                format="pdf",
                  bbox_inches="tight")
    logger.info(f"Saved correlation heatmap to {plot_file}")


if __name__ == "__main__":
    fire.Fire(benchmark_dataset)
