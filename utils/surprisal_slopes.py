"""Shared OLS and plotting for paired surprisal runs."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def fit_slopes(data: pd.DataFrame, model: str, metrics: list) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        for condition in ("base", "instruct"):
            slope, intercept = np.polyfit(data[metric], data[f"surprisal_{condition}"], 1)
            rows.append({
                "model": model,
                "metric": metric,
                "condition": condition,
                "slope": slope,
                "intercept": intercept,
            })
    return pd.DataFrame(rows)


def plot_slope_comparison(data: pd.DataFrame, slopes: pd.DataFrame, names: dict,
                          path: Path, seed: Optional[int] = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (metric, title) in zip(axes, names.items()):
        for condition, color, height in (("base", "C0", 0.98), ("instruct", "C1", 0.90)):
            sns.regplot(data=data, x=metric, y=f"surprisal_{condition}", ax=ax, seed=seed,
                        scatter_kws={"alpha": 0.4, "color": color}, line_kws={"color": color})
            slope = slopes.loc[(slopes["metric"] == metric) & (slopes["condition"] == condition), "slope"].item()
            ax.text(0.02, height, f"{condition.capitalize()} slope = {slope:.4f}", transform=ax.transAxes,
                    fontsize=12, color=color, va="top")
        ax.set_title(f"Slope Comparison — {title}")
        ax.set_xlabel(title)
        ax.set_ylabel("surprisal")
        ax.legend([], [], frameon=False)
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)
