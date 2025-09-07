import fire
from datasets import load_dataset
import pandas as pd
from scipy.stats import spearmanr
import seaborn as sns
import matplotlib.pyplot as plt
from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized

logger = CustomLogger(__name__)

# CEFR mapping
CEFR_MAP = {
    0: "A1",
    1: "A2",
    2: "B1",
    3: "B2",
    4: "C1",
    5: "C2",
}


def compute_complexity_score(sentence: str) -> float:
    return len(sentence.split(" "))
    # return compute_dlt_complexity_normalized(sentence)["total"]


def analyze_cefr_dlt(dataset_split: str = "train",
                     plot_file: str = "cefr_dlt_plot.pdf"):
    """
    Analyze correlation between CEFR level and DLT score, and produce a plot.

    Args:
        dataset_split (str): Which split to use ("train", "validation", "test").
        plot_file (str): Path to save PDF plot.
    """
    # Load CEFR-SP dataset from Hugging Face
    dataset = load_dataset("edesaras/CEFR-Sentence-Level-Annotations",
                           split=dataset_split)

    # Convert to DataFrame
    df = pd.DataFrame(dataset)

    # Keep only examples where annotators agree
    df = df[df["Annotator I"] == df["Annotator II"]].copy()

    # Map to CEFR labels
    df["cefr_label"] = df["Annotator I"].map(CEFR_MAP)

    # Compute DLT scores
    df["dlt"] = df["text"].apply(compute_complexity_score)

    # Spearman correlation
    corr, pval = spearmanr(df["Annotator I"], df["dlt"])
    logger.info(f"Spearman correlation (DLT vs CEFR level): ρ={corr:.4f}, p={pval:.4g}")

    # ---- Plotting ----
    sns.set(style="whitegrid", font_scale=1.2)
    plt.figure(figsize=(8, 5))

    ax = sns.boxplot(x="cefr_label", y="dlt", data=df, order=["A1","A2","B1","B2","C1","C2"])
    ax.set_title(f"DLT Complexity by CEFR Level ({dataset_split} split)", fontsize=14)
    ax.set_xlabel("CEFR Level")
    ax.set_ylabel("DLT Score")

    plt.tight_layout()
    plt.savefig(plot_file)
    logger.info(f"Saved plot to {plot_file}")


if __name__ == "__main__":
    fire.Fire(analyze_cefr_dlt)
