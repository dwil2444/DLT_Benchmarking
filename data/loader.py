# ./data/loader.py
from typing import List, Dict, Any, Optional
from datasets import load_dataset, concatenate_datasets
from utils.logger import CustomLogger

logger = CustomLogger(__name__)

SUPPORTED_DATASETS = ["asset", "wiki_auto", "multisim", "qa_srl"]

# MultiSim must be filtered via BUILDER CONFIGS (subcorpora), not dataset.filter().
# The MultiSim builder does not emit a per-row "dataset_name" field.
ALLOWED_MULTISIM_CONFIGS = [
    # French
    "CLEAR",
    "WikiLargeFR",

    # German
    "GEOLinoTest",
    "TextComplexityDE",

    # Italian
    "AdminIt",
    "SimpitikiWiki",
    "PaCCSS-IT",
    "Teacher",
    "Terence",
]

# Map MultiSim builder config -> language code (ISO-ish).
# Adjust codes if your downstream expects something different.
LANG_BY_MULTISIM_CONFIG = {
    # French
    "CLEAR": "fr",
    "WikiLargeFR": "fr",

    # German
    "GEOLinoTest": "de",
    "TextComplexityDE": "de",

    # Italian
    "AdminIt": "it",
    "SimpitikiWiki": "it",
    "PaCCSS-IT": "it",
    "Teacher": "it",
    "Terence": "it",
}


def load_hf_dataset(
    dataset_name: str,
    split: str = "validation",
    limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Load and normalize a HuggingFace dataset for simplification benchmarking.

    Args:
        dataset_name (str): Name of dataset ("asset", "wiki_auto", "multisim", "qa_srl").
        split (str): Split name to load (default "validation").
        limit (int, optional): If set, truncate dataset to first `limit` examples.

    Returns:
        List[Dict[str, Any]]: List of examples, each with:
            - "source" (str): the original sentence
            - "references" (List[str]): list of simplified sentences
        MultiSim examples additionally include:
            - "lang" (str): language code inferred from builder config
            - "multisim_config" (str): builder config name (useful for debugging)
    """
    ds_name = dataset_name.lower()

    if ds_name == "asset":
        dataset = load_dataset("asset", split=split)
        if limit:
            dataset = dataset.select(range(limit))
        normalized = [
            {"source": ex["original"], "references": ex["simplifications"]}
            for ex in dataset
        ]
        return normalized

    elif "wiki" in ds_name:
        dataset = load_dataset(
            "chaojiang06/wiki_auto",
            "manual",
            split="test",
            trust_remote_code=True,
        )
        if limit:
            dataset = dataset.select(range(limit))
        normalized = [
            {"source": ex["normal_sentence"], "references": ex["simple_sentence"]}
            for ex in dataset
        ]
        return normalized

    elif ds_name == "multisim":
        # Load only the allowed MultiSim subcorpora via builder configs, then concatenate.
        loaded_splits = []

        for cfg in ALLOWED_MULTISIM_CONFIGS:
            lang = LANG_BY_MULTISIM_CONFIG.get(cfg)
            if lang is None:
                logger.error(
                    f"[MultiSim] Skipping config '{cfg}' (missing LANG_BY_MULTISIM_CONFIG entry)."
                )
                continue

            try:
                ds_cfg = load_dataset(
                    "MichaelR207/MultiSim",
                    cfg,
                    split=split,
                    trust_remote_code=True,
                )

                # Add metadata so downstream can identify language/source subcorpus.
                ds_cfg = ds_cfg.add_column("lang", [lang] * len(ds_cfg))
                ds_cfg = ds_cfg.add_column("multisim_config", [cfg] * len(ds_cfg))

                loaded_splits.append(ds_cfg)

            except Exception as e:
                logger.error(f"[MultiSim] Skipping config '{cfg}' (failed to load): {e}")

        if not loaded_splits:
            raise ValueError(
                "No MultiSim configs could be loaded. "
                "Check ALLOWED_MULTISIM_CONFIGS against the upstream MultiSim BUILDER_CONFIGS."
            )

        dataset = concatenate_datasets(loaded_splits).shuffle(seed=3600)

        if limit:
            dataset = dataset.select(range(limit))

        normalized = [
            {
                "source": ex["original"],
                "references": ex["simple"]["simplifications"],
                "lang": ex["lang"],
                "multisim_config": ex["multisim_config"],
            }
            for ex in dataset
        ]
        return normalized

    elif "qa_srl" in ds_name:
        dataset = load_dataset("biu-nlp/qa_srl2020", split=split, trust_remote_code=True)
        if limit:
            dataset = dataset.select(range(limit))
        for ex in dataset:
            logger.info(ex)
        normalized = []
        return normalized

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Supported: {SUPPORTED_DATASETS}"
        )
