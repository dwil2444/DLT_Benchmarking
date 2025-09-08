# ./data/loader.py

from typing import List, Dict, Any
from datasets import load_dataset

SUPPORTED_DATASETS = ["asset", "wiki_auto", "multisim_newsela_en", "multisim_newsela_es"]


def load_hf_dataset(dataset_name: str,
                    split: str = "validation",
                    limit: int = None) -> List[Dict[str, Any]]:
    """
    Load and normalize a HuggingFace dataset for simplification benchmarking.

    Args:
        dataset_name (str): Name of dataset ("asset", "wiki_auto",
                            "multisim_newsela_en", "multisim_newsela_es").
        split (str): Split name to load (default "validation").
        limit (int, optional): If set, truncate dataset to first `limit` examples.

    Returns:
        List[Dict[str, Any]]: List of examples, each with:
            - "source" (str): the original sentence
            - "references" (List[str]): list of simplified sentences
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

    elif "wiki" in ds_name:
        dataset = load_dataset("chaojiang06/wiki_auto", "manual", split="test")
        if limit:
            dataset = dataset.select(range(limit))
        normalized = [
            {"source": ex["normal_sentence"], "references": ex["simple_sentence"]}
            for ex in dataset
        ]

    elif ds_name in ["multisim_newsela_en", "multisim_newsela_es"]:
        dataset = load_dataset("MichaelR207/MultiSim", split=split, trust_remote_code=True)
        #lang = "Newsela_en" if "en" in ds_name else "Newsela_es"
        #dataset = dataset.filter(lambda ex: ex["dataset_name"] == lang)
        if limit:
            dataset = dataset.select(range(limit))
        normalized = [
            {"source": ex["original"], "references": ex["simple"]['simplifications'][0]}
            for ex in dataset
        ]

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Supported: {SUPPORTED_DATASETS}"
        )

    return normalized
