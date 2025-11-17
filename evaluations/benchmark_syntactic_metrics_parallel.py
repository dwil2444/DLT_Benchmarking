import fire
import pandas as pd
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from multiprocessing import Pool

from data.loader import load_hf_dataset
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from utils.logger import CustomLogger

logger = CustomLogger(__name__)


# ----------------------
#   METRIC COMPUTATION
# ----------------------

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


# -------------------------------------
#   MULTIPROCESSING WORKER FUNCTION
# -------------------------------------

def process_one(example):
    """
    Run metric computation for a single dataset entry.
    Must be top-level so that multiprocessing can pickle it.
    """
    src = example["source"]
    refs = example["references"]

    # Source metrics
    src_metrics = compute_all_metrics(src)

    # Reference metrics
    ref_metrics_list = [compute_all_metrics(r) for r in refs]
    avg_ref_metrics = {
        k: sum(m[k] for m in ref_metrics_list) / len(ref_metrics_list)
        for k in src_metrics
    }

    # Deltas
    delta_metrics = {f"Δ {k}": src_metrics[k] - avg_ref_metrics[k] for k in src_metrics}

    return {"source": src, **src_metrics, **avg_ref_metrics, **delta_metrics}


# ----------------------
#   PLOTTING & STATS
# ----------------------

def summarize_metrics(df: pd.DataFrame, metrics: list):
    for metric in metrics:
        delta_col = f"Δ {metric}"
        mean_delta = df[delta_col].mean()
        median_delta = df[delta_col].median()
        pct_positive = (df[delta_col] > 0).mean() * 100
        logger.info(f"{metric.upper()} summary:")
        logger.info(f"  Mean Δ{metric.upper()}: {mean_delta:.2f}")
        logger.info(f"  Median Δ{metric.upper()}: {median_delta:.2f}")
        logger.info(f"  % of examples with Δ{metric.upper()} > 0: {pct_positive:.1f}%")


def plot_positive_deltas(df: pd.DataFrame, filename: str, dataset_name: str):
    delta_cols = [c for c in df.columns if c.startswith("Δ ")]
    stats = []

    for col in delta_cols:
        pct_positive = (df[col] > 0).mean() * 100
        stats.append({
            "metric": col.replace("Δ ", "").upper(),
            "pct_positive": pct_positive
        })

    plot_df = pd.DataFrame(stats)

    plt.figure(figsize=(8, 6))
    ax = sns.barplot(
        data=plot_df,
        x="metric",
        y="pct_positive",
        color="skyblue",
        edgecolor="black",
    )

    for i, row in plot_df.iterrows():
        ax.text(i, row["pct_positive"] + 0.3,
                f"{row['pct_positive']:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.ylabel("% of Examples with Δ > 0")
    plt.xlabel("")
    plt.title(f"Proportion of Examples Simplified Across Metrics ({dataset_name})")
    plt.tight_layout()
    plt.savefig(filename, format="pdf", bbox_inches="tight")
    logger.info(f"Saved positive delta barplot to {filename}")


def plot_correlations(df: pd.DataFrame, filename: str, dataset_name: str):
    delta_cols = [c for c in df.columns if c.startswith("Δ ")]
    corr = df[delta_cols].corr(method="spearman")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title(f"Pairwise Spearman correlation of Δ metrics ({dataset_name})")
    plt.tight_layout()
    plt.savefig(filename, format="pdf", bbox_inches="tight")
    logger.info(f"Saved correlation heatmap to {filename}")


# ----------------------
#       MAIN
# ----------------------

def benchmark_dataset(
    dataset_name: str = "asset",
    split: str = "validation",
    plot_file: str = "metrics_correlation.pdf",
    output_csv: str = "metrics_results.csv",
    limit: int = None,
    workers: int = 128,
):
    """
    Benchmark syntactic complexity metrics using multiprocessing.
    """
    dataset = load_hf_dataset(dataset_name, split=split, limit=limit)
    logger.info(f"Processing {dataset_name}:{split} with {len(dataset)} examples...")
    logger.info(f"Using {workers} worker processes.")

    # ---- Parallel Processing ----
    with Pool(processes=workers) as p:
        records = list(
            tqdm(
                p.imap(process_one, dataset),
                total=len(dataset),
                desc="Computing metrics",
            )
        )

    # Build DataFrame
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved metrics to {output_csv}")

    # Summary + Plots
    summarize_metrics(df, ["dlt_core", "dlt_full", "mdl", "tunit_len", "length", "sub_clause"])
    plot_correlations(df, plot_file, dataset_name)
    delta_plot_file = plot_file.replace(".pdf", "_deltas.pdf")
    plot_positive_deltas(df, delta_plot_file, dataset_name)


# ----------------------
#   ENTRY POINT
# ----------------------

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    fire.Fire(benchmark_dataset)
