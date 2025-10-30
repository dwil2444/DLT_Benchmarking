#!/usr/bin/env python3
"""
Preprocess the HotpotQA (distractor) dataset using ONLY the supporting-facts paragraphs.
Output format matches the Quoref style for readability and downstream compatibility.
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


def build_supporting_context(context_dict, supporting_facts):
    """Build context from only the paragraphs whose titles appear in supporting_facts."""
    titles = context_dict.get("title", [])
    sentences = context_dict.get("sentences", [])
    support_titles = {t for t in supporting_facts.get("title", [])}
    joined = []

    for title, sents in zip(titles, sentences):
        if title not in support_titles:
            continue
        para = clean_text(" ".join(sents))
        # joined.append(f"[{title}] {para}")
        joined.append(f"{para}")

    return "\n\n".join(joined)


def main(
    outfname: str = "data/hotpotqa_pretty/validation.json",
    split: str = "validation",
    config: str = "distractor",
):
    """Create a Quoref-style JSON file for HotpotQA using only supporting paragraphs."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)
    dataset = load_dataset("hotpot_qa", config)

    if split not in dataset:
        raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")

    data = dataset[split]
    records = []

    for i, ex in enumerate(tqdm(data, desc=f"Processing HotpotQA ({config}/{split})")):
        qid = ex["id"]
        question = clean_text(ex["question"])
        answer = clean_text(ex["answer"])
        context_dict = ex["context"]
        supporting_facts = ex["supporting_facts"]

        context = build_supporting_context(context_dict, supporting_facts)
        if not question or not answer or not context:
            continue

        entry = {
            "id": f"hotpotqa-{i:04d}",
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

    logger.info(f"✅ Saved {len(records)} HotpotQA ({config}/{split}) examples to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
