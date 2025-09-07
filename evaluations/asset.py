import fire
import pandas as pd
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from datasets import load_dataset
from dlt.complexity import compute_dlt_complexity_normalized
from utils.logger import CustomLogger
import evaluate

logger = CustomLogger(__name__)
sari_metric = evaluate.load("sari")

def compute_dlt(text: str) -> float:
    return compute_dlt_complexity_normalized(text)["total"]


def benchmark_asset_dlt(plot_file: str = "asset_delta_dlt_vs_sari.pdf"):
    """
    Benchmark ΔDLT and SARI on ASSET dataset.

    Args:
        plot_file (str): Path to save scatter plot of ΔDLT vs SARI.
    """
    dataset = load_dataset("asset", split="validation")
    records = []

    logger.info("Processing ASSET examples...")
    for example in tqdm(dataset, desc="Computing DLT and SARI"):
        src = example["original"]
        refs = example["simplifications"]

        dlt_src = compute_dlt(src)
        dlt_refs = [compute_dlt(r) for r in refs]
        avg_dlt_ref = sum(dlt_refs) / len(dlt_refs)
        delta_dlt = dlt_src - avg_dlt_ref

        sari_score = sari_metric.compute(
            predictions=[refs[0]],  # single system output (use 1 ref as "prediction")
            references=[refs],
            sources=[src]
        )["sari"]

        records.append({
            "source": src,
            "dlt_src": dlt_src,
            "avg_dlt_ref": avg_dlt_ref,
            "delta_dlt": delta_dlt,
            "sari": sari_score
        })

    df = pd.DataFrame(records)

    # Summary stats
    mean_delta = df["delta_dlt"].mean()
    median_delta = df["delta_dlt"].median()
    pct_positive = (df["delta_dlt"] > 0).mean() * 100

    logger.info(f"Mean ΔDLT: {mean_delta:.2f}")
    logger.info(f"Median ΔDLT: {median_delta:.2f}")
    logger.info(f"% of examples with ΔDLT > 0: {pct_positive:.1f}%")
    logger.info(f"Spearman ΔDLT vs SARI:")
    rho, p = df["delta_dlt"].corr(df["sari"], method="spearman"), \
             df["delta_dlt"].corr(df["sari"], method="pearson")
    logger.info(f"  Spearman ρ = {rho:.3f}")
    logger.info(f"  Pearson r  = {p:.3f}")

    # Plot ΔDLT vs SARI
    sns.set(style="whitegrid")
    plt.figure(figsize=(6.5, 4.5))
    sns.scatterplot(data=df, x="delta_dlt", y="sari", alpha=0.7)
    plt.title("ASSET: ΔDLT vs SARI")
    plt.xlabel("ΔDLT (source - reference avg)")
    plt.ylabel("SARI Score")
    plt.axhline(y=df['sari'].mean(), color='gray', linestyle='--', linewidth=1)
    plt.axvline(x=0, color='red', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig(plot_file,
                format="pdf",
                bbox_inches='tight',
                transparent=False)
    logger.info(f"Saved plot to {plot_file}")


if __name__ == "__main__":
    fire.Fire(benchmark_asset_dlt)
