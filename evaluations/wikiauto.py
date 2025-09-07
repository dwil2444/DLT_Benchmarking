import fire
import pandas as pd
from datasets import load_dataset
from dlt.complexity import compute_dlt_complexity_normalized
from utils.logger import CustomLogger
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
tqdm.pandas()

logger = CustomLogger(__name__)


def compute_dlt(text: str) -> float:
    return compute_dlt_complexity_normalized(text)["total"]


def benchmark_dlt(split: str = "train",
                  max_examples: int = None,
                  plot_file: str = "delta_dlt_distribution.pdf"):
    """
    Benchmark DLT as a simplification signal on WikiAuto dataset.

    Args:
        split (str): Dataset split to use ("train", "validation", "test").
        max_examples (int): Max examples to process (for speed/debug).
        plot_file (str): Path to save ΔDLT histogram.
    """
    # Load dataset
    dataset = load_dataset("chaojiang06/wiki_auto", "manual", split="train")

    # Truncate if needed
    if max_examples:
        dataset = dataset.select(range(max_examples))

    # Convert to DataFrame
    df = pd.DataFrame(dataset)

    # Compute DLT scores
    logger.info("Computing DLT scores...")
    df["dlt_source"] = df["normal_sentence"].apply(compute_dlt)
    df["dlt_target"] = df["simple_sentence"].apply(compute_dlt)
    df["delta_dlt"] = df["dlt_source"] - df["dlt_target"]

    # Summary stats
    mean_delta = df["delta_dlt"].mean()
    median_delta = df["delta_dlt"].median()
    pct_positive = (df["delta_dlt"] > 0).mean() * 100

    logger.info(f"Mean ΔDLT: {mean_delta:.2f}")
    logger.info(f"Median ΔDLT: {median_delta:.2f}")
    logger.info(f"% of examples with ΔDLT > 0: {pct_positive:.1f}%")
    logger.info(f"Total examples: {len(df)}")

    # Plot distribution
    sns.set(style="whitegrid")
    plt.figure(figsize=(8, 4))
    sns.histplot(df["delta_dlt"], bins=40, kde=True, color="steelblue")
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title(f"ΔDLT Distribution ({split} split)")
    plt.xlabel("ΔDLT = DLT(source) - DLT(target)")
    plt.tight_layout()
    plt.savefig(plot_file,
                format="pdf",
                bbox_inches='tight',
                transparent=False)
    logger.info(f"Saved ΔDLT histogram to {plot_file}")


if __name__ == "__main__":
    fire.Fire(benchmark_dlt)
