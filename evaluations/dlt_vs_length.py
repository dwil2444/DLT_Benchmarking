import fire
import pandas as pd
from datasets import load_dataset
from scipy.stats import spearmanr, kendalltau
from utils.logger import CustomLogger
from evaluations.wikiauto import compute_dlt

logger = CustomLogger(__name__)


def compare_dlt_length(split="train", config="manual"):
    # load dataset
    df = load_dataset("chaojiang06/wiki_auto", config, split=split).to_pandas()

    # compute metrics
    df["dlt_source"] = df["normal_sentence"].apply(compute_dlt)
    df["dlt_target"] = df["simple_sentence"].apply(compute_dlt)
    df["delta_dlt"] = df["dlt_source"] - df["dlt_target"]

    df["len_source"] = df["normal_sentence"].str.split().str.len()
    df["len_target"] = df["simple_sentence"].str.split().str.len()
    df["delta_len"] = df["len_source"] - df["len_target"]

    # correlation with reference score (gleu_score)
    rho_dlt, p_dlt = spearmanr(df["delta_dlt"], df["gleu_score"])
    rho_len, p_len = spearmanr(df["delta_len"], df["gleu_score"])

    logger.info(f"[{split} split]")
    logger.info(f"ΔDLT vs GLEU: Spearman rho={rho_dlt:.3f}, p={p_dlt:.3g}")
    logger.info(f"ΔLen vs GLEU: Spearman rho={rho_len:.3f}, p={p_len:.3g}")

    # agreement on ranking between ΔDLT and ΔLen
    tau, p_tau = kendalltau(df["delta_dlt"], df["delta_len"])
    logger.info(f"Rank agreement (ΔDLT vs ΔLen): Kendall tau={tau:.3f}, p={p_tau:.3g}")


if __name__ == "__main__":
    fire.Fire(compare_dlt_length)
