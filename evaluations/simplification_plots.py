import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils.logger import CustomLogger

logger = CustomLogger(__name__)


def plot_positive_deltas(df: pd.DataFrame, filename: str, dataset_name: str):
    """
    Generate and save barplot of % Δ > 0 for each metric.

    Args:
        df (pd.DataFrame): DataFrame with delta columns (prefixed "Δ ").
        filename (str): Path to save the barplot.
        dataset_name (str): Name of dataset for title.
    """
    delta_cols = [c for c in df.columns if c.startswith("Δ ")]

    stats = []
    for col in delta_cols:
        pct_positive = (df[col] > 0).mean() * 100
        stats.append({"metric": col.replace("Δ ", "").upper(), "pct_positive": pct_positive})

    plot_df = pd.DataFrame(stats)

    plt.figure(figsize=(8, 6))
    ax = sns.barplot(data=plot_df, x="metric", y="pct_positive",
                     color="skyblue", edgecolor="black")

    for i, row in plot_df.iterrows():
        ax.text(i, row["pct_positive"] + 0.3, f"{row['pct_positive']:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.ylabel("% of Examples with Δ > 0")
    plt.xlabel("")
    plt.title(f"Proportion of Examples Simplified Across Metrics ({dataset_name})")
    plt.tight_layout()
    plt.savefig(filename, format="pdf", bbox_inches="tight")
    plt.close()
    logger.info(f"Saved positive delta barplot to {filename}")


def plot_correlations(df: pd.DataFrame, filename: str, dataset_name: str):
    """Generate and save correlation heatmap for delta metrics."""
    delta_cols = [c for c in df.columns if c.startswith("Δ ")]
    corr = df[delta_cols].corr(method="spearman")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title(f"Pairwise Spearman correlation of Δ metrics ({dataset_name})")
    plt.tight_layout()
    plt.savefig(filename, format="pdf", bbox_inches="tight")
    plt.close()
    logger.info(f"Saved correlation heatmap to {filename}")
