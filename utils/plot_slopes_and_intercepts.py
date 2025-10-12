import json
import re
import math
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Union

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from fire import Fire
from spacy.lang.en.stop_words import STOP_WORDS
from scipy.stats import linregress, gaussian_kde
from tabulate import tabulate
from collections import defaultdict

from utils.logger import CustomLogger
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from utils.complexity_tradeoff import load_records, tokenize_words, compute_all_metrics, compute_lexical_complexity, get_hdr_mask

logger = CustomLogger(__name__)

def plot_slope_vs_intercept(
    datasets: list,
    output_dir : str,
    target_metric: str = "entropy",
    model_names: list = ["gemma", "meta-llama", "mistralai", "Qwen"],
    output_path: str = None,
    #stats_path: str = None,
    text_field: str = "question",
    lexical_filtering: bool=False,
    hdr_coverage: float = 0.38,
):
    """Compare before vs after lexical HDR control for a chosen metric (entropy or surprisal)."""

    #TODO implement lexical filtering

    if target_metric not in {"entropy", "surprisal"}:
        raise ValueError("target_metric must be 'entropy' or 'surprisal'")

    for dataset_name in datasets:

        metric_names = ["dlt_core", "dlt_full"]
        slope_intercept_dict = {}

        for mn in metric_names:
            slope_intercept_dict[mn] = defaultdict(list)

        for model_name in model_names:

            input_path = output_dir + "/" + model_name + "_" + dataset_name + "_answers.json"

            records = load_records(input_path)

            # -----------------------
            # Build corpus-level word frequency
            # -----------------------
            logger.info("Building corpus-level word frequency counts...")
            all_tokens = []
            for rec in records:
                text = rec.get(text_field, "")
                all_tokens.extend(tokenize_words(text.lower()))
            freq_counter = Counter(all_tokens)
            total_tokens = sum(freq_counter.values())
            freq_dict = {word: count / total_tokens for word, count in freq_counter.items()}
            logger.info(f"Computed frequencies for {len(freq_dict)} unique tokens.")

            # -----------------------
            # Compute syntactic + lexical metrics
            # -----------------------
            rows = []
            for rec in tqdm(records, desc=f"Computing metrics for {target_metric}"):
                text = rec.get(text_field, "")
                syntactic = compute_all_metrics(text)
                lexical = compute_lexical_complexity(text, freq_dict=freq_dict)
                base = {
                    "id": rec.get("id", None),
                    target_metric: float(rec.get(target_metric, 0.0)),
                }
                base.update(syntactic)
                base.update(lexical)
                rows.append(base)

            df = pd.DataFrame(rows)

            if lexical_filtering:
                # -----------------------
                # HDR lexical filtering (now includes avg_log_freq)
                # -----------------------
                mask_ttr = get_hdr_mask(df["lex_ttr"], coverage=hdr_coverage)
                mask_len = get_hdr_mask(df["avg_word_len"], coverage=hdr_coverage)
                mask_density = get_hdr_mask(df["lex_density"], coverage=hdr_coverage)
                mask_freq = get_hdr_mask(df["avg_log_freq"], coverage=hdr_coverage)
                mask = mask_ttr & mask_len & mask_density
        
                df_after = df[mask].reset_index(drop=True)
                retained = mask.mean() * 100
                logger.info(
                    f"Lexical HDR control applied ({hdr_coverage*100:.0f}%): retained {len(df_after)} samples "
                    f"({retained:.2f}% of total)"
                )

                df = df_after

            # -----------------------
            # Regression + Plotting
            # -----------------------

            for i, m in enumerate(metric_names):
               
                valid = df[[m, target_metric]].dropna()
                if len(valid) > 2:
                    slope, intercept, r_val, p_val, stderr = linregress(valid[m], valid[target_metric])
                    slope_intercept_dict[m]["Slope"].append(slope)
                    slope_intercept_dict[m]["Intercept"].append(intercept)
                    slope_intercept_dict[m]["Model"].append(model_name)

        
        for mn in metric_names:

            metric_dict = dict(slope_intercept_dict[mn])

            metric_df = pd.DataFrame(metric_dict)

            sns.set(style="whitegrid")

            sns.scatterplot(data=metric_dict, x="Slope", y="Intercept", hue="Model", alpha=0.3)
            

            if lexical_filtering == True:
                output_path = f"{dataset_name}_{target_metric}_{mn}_slope_vs_intercept_compare_with_lexical_filtering.png"
                plt.title(f"{target_metric.capitalize()} With Lexical Filtering (HDR {hdr_coverage*100:.0f}%)")

            else:
                output_path = f"{dataset_name}_{target_metric}_{mn}_slope_vs_intercept_compare_no_lexical_filtering.png"
                plt.title(f"{target_metric.capitalize()} No Lexical Filtering") 


            plt.xlabel("Slope")
            plt.ylabel("Intercept")
            plt.tight_layout(rect=[0, 0, 1, 0.97])
            
            plt.savefig(output_path, format="png", bbox_inches="tight")

            plt.close()

            logger.info(f"Saved comparison plot to {output_path}")



if __name__ == "__main__":
    Fire(plot_slope_vs_intercept)