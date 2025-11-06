#!/usr/bin/env python3
"""
Preprocess the CosmosQA dataset into Quoref-style JSON format for downstream evaluation.
Each record contains fields: id, instruction, context, question, and gold_answers.
Excludes examples where the correct answer is 'None of the above choices'.
"""

import json
import os
import re
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def clean_text(text):
    """Normalize whitespace and remove stray underscores."""
    if isinstance(text, list):
        text = " ".join(text)
    text = re.sub(r"_+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main(
    outfname: str = "data/cosmosqa/eval.json",
    split: str = "validation",
):
    """Create a Quoref-style JSON file for CosmosQA."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)
    dataset = load_dataset("allenai/cosmos_qa", trust_remote_code=True)

    if split not in dataset:
        raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")

    data = dataset[split]
    records = []

    for i, ex in enumerate(tqdm(data, desc=f"Processing CosmosQA ({split})")):
        qid = ex.get("id", f"cosmosqa-{i:04d}")
        context = clean_text(ex["context"])
        question = clean_text(ex["question"])

        # Identify the correct answer based on label index
        label = ex.get("label", None)
        if label is None or not isinstance(label, int):
            continue
        answer_key = f"answer{label}"
        answer = clean_text(ex.get(answer_key, ""))

        # Skip incomplete or invalid examples
        if not context or not question or not answer:
            continue

        # Exclude 'None of the above' style answers
        if "none of the above" in answer.lower():
            continue

        entry = {
            "id": qid,
            "instruction": (
                "Answer the question based on the given context. "
                "Return the answer as a short span from the context in JSON format: "
                '{ \"answer\": \"<span>\" }.'
            ),
            "context": context,
            "question": question,
            "gold_answers": [answer],
        }
        records.append(entry)

    with open(outfname, "w", encoding="utf-8") as fout:
        json.dump(records, fout, indent=4, ensure_ascii=False)

    logger.info(f"✅ Saved {len(records)} CosmosQA ({split}) examples to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
