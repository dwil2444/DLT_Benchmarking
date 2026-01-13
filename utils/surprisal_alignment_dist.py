#!/usr/bin/env python3
import json
import os
from pathlib import Path
from typing import Dict, Any, Union

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from fire import Fire
from scipy.stats import skew
from tabulate import tabulate

from utils.logger import CustomLogger

logger = CustomLogger(__name__)

# -------------------------
# Optional display-name mapping for plot strings
# (This script doesn't directly plot dlt_core/dlt_full, but you may reference
# "DLT" in titles/filenames and want it to appear as "LACE".)
# -------------------------
DISPLAY_TITLE_MAP = {
    "DLT": "LACE",
    "dlt": "lace",
}

def apply_display_renames(s: str, use_lace_names: bool) -> str:
    if not use_lace_names or not isinstance(s, str):
        return s
    # simple token replacement; keeps everything else unchanged
    for k, v in DISPLAY_TITLE_MAP.items():
        s = s.replace(k, v)
    return s


# -----------------------
# Data loading utilities
# -----------------------
def load_surprisal_records(path: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """
    Load JSON or JSONL and return a dict keyed by ID for fast pairing.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)

        if first == "[":
            data = json.load(f)
        else:
            data = [json.loads(line) for line in f if line.strip()]

    # Key by ID
    return {rec["id"]: rec for rec in data}


# -----------------------
# Plotting + Stats (paired only)
# -----------------------
def plot_surprisal_distributions(
    base_json: str,
    instruct_json: str,
    output_dir: str = "surprisal_distributions_out",
    plot_filename: str = "surprisal_distributions.pdf",
    stats_filename: str = "surprisal_stats.csv",
    palette: str = "deep",
    use_lace_names: bool = True,
):
    """
    Compare surprisals for base vs instruct models **only on valid pairs**:
        - both must have non-empty responses

    Note:
      This script doesn't compute DLT/LACE metrics directly, but we still support
      LACE naming in plot titles/filenames if you want consistency across figures.
    """

    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info("Loading base model records...")
    base_map = load_surprisal_records(base_json)

    logger.info("Loading instruct model records...")
    instr_map = load_surprisal_records(instruct_json)

    # Pair only where both exist AND both responded
    common_ids = sorted(set(base_map) & set(instr_map))
    logger.info(f"Found {len(common_ids)} IDs in common before filtering.")

    base_vals, instr_vals = [], []

    for _id in tqdm(common_ids, desc="Filtering valid pairs"):
        b = base_map[_id]
        i = instr_map[_id]

        b_resp = b.get("model_response", "").strip()
        i_resp = i.get("model_response", "").strip()

        # Keep only if BOTH responded
        if b_resp == "" or i_resp == "":
            continue

        try:
            b_s = float(b.get("surprisal", 0.0))
            i_s = float(i.get("surprisal", 0.0))
        except:
            continue

        base_vals.append(b_s)
        instr_vals.append(i_s)

    logger.info(f"[✓] Retained {len(base_vals)} paired examples after filtering.")

    base_s = np.array(base_vals, dtype=float)
    instruct_s = np.array(instr_vals, dtype=float)

    # Assemble a DataFrame for plotting
    df = pd.DataFrame({
        "surprisal": np.concatenate([base_s, instruct_s]),
        "model": (["base"] * len(base_s)) + (["instruct"] * len(instruct_s)),
    })

    sns.set(style="whitegrid", palette=palette)
    plt.figure(figsize=(10, 6))

    # Histogram + KDE
    sns.histplot(
        data=df, x="surprisal", hue="model",
        bins=40, stat="density", alpha=0.3, element="step"
    )
    sns.kdeplot(
        data=df, x="surprisal", hue="model",
        fill=True, common_norm=False, linewidth=2, alpha=0.25
    )

    title = "Paired Surprisal Distribution (Valid Responses Only)"
    title = apply_display_renames(title, use_lace_names)

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Surprisal", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.grid(alpha=0.3)

    # If you want filename consistency, optionally rewrite filenames too
    plot_filename_final = apply_display_renames(plot_filename, use_lace_names)
    stats_filename_final = apply_display_renames(stats_filename, use_lace_names)

    plot_path = Path(output_dir) / plot_filename_final
    plt.savefig(plot_path, format="pdf", bbox_inches="tight", transparent=True)
    plt.close()

    logger.info(f"[✓] Saved surprisal distribution plot to {plot_path}")

    # Summary stats
    stats_rows = []
    for model_name, arr in [("base", base_s), ("instruct", instruct_s)]:
        arr = arr[~np.isnan(arr)]
        stats_rows.append({
            "model": model_name,
            "n": len(arr),
            "mean": arr.mean(),
            "median": np.median(arr),
            "std": arr.std(),
            "min": arr.min(),
            "max": arr.max(),
            "skewness": skew(arr),
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_path = Path(output_dir) / stats_filename_final
    stats_df.to_csv(stats_path, index=False)
    logger.info(f"[✓] Saved surprisal stats to {stats_path}")

    # Skewness table for logs
    table_data = []
    for _, row in stats_df.iterrows():
        flag = "⚠️ HIGH SKEW" if abs(row["skewness"]) > 1 else ""
        table_data.append([row["model"], f"{row['skewness']:.3f}", flag])

    md_table = tabulate(table_data, headers=["Model", "Skewness", "Flag"], tablefmt="github")
    logger.info("\n=== Skewness per Model (Paired) ===\n" + md_table)


# -----------------------
# CLI entrypoint
# -----------------------
def main(
    base_json: str,
    instruct_json: str,
    output_dir: str = "surprisal_distributions_out",
    plot_filename: str = "surprisal_distributions.pdf",
    stats_filename: str = "surprisal_stats.csv",
    palette: str = "deep",
    use_lace_names: bool = True,
):
    return plot_surprisal_distributions(
        base_json=base_json,
        instruct_json=instruct_json,
        output_dir=output_dir,
        plot_filename=plot_filename,
        stats_filename=stats_filename,
        palette=palette,
        use_lace_names=use_lace_names,
    )


if __name__ == "__main__":
    Fire(main)
