#!/usr/bin/env python3
"""
Preprocess the QAMR dataset (biu-nlp/qamr) into an instruction-based JSON format.

Each entry in the dataset corresponds to a (sentence, predicate, question, answers) example.
Output JSON matches QA-SRL 2020 format for downstream compatibility.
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
    """Normalize whitespace and remove underscores."""
    if isinstance(text, list):
        text = " ".join(text)
    text = re.sub(r"_+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main(outfname: str = "data/qamr/eval.json", split: str = "validation"):
    """Preprocess the HuggingFace QAMR dataset into unified JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)
    dataset = load_dataset("biu-nlp/qamr")

    if split not in dataset:
        raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")

    total_written = 0
    with open(outfname, "w", encoding="utf-8") as fout:
        fout.write("[\n")

        for i, ex in enumerate(tqdm(dataset[split], desc=f"Processing QAMR ({split})")):
            sentence = clean_text(ex["sentence"])
            predicate = ex.get("predicate", "")
            question = clean_text(ex["question"])
            answers = ex.get("answers", [])

            if not question or not answers:
                continue

            entry = {
                "id": f"qamr-{i:05d}",
                "instruction": (
                    "Given a sentence and a highlighted predicate, answer the question by "
                    "extracting the correct span from the sentence. Return the answer in "
                    "JSON format: { \"answer\": \"<span>\" }."
                ),
                "sentence": sentence,
                "predicate": predicate,
                "question": question,
                "gold_answers": answers,
            }

            json.dump(entry, fout, ensure_ascii=False)
            fout.write(",\n")
            total_written += 1

        # remove trailing comma and newline, close JSON array
        fout.seek(fout.tell() - 2)
        fout.write("\n]")

    logger.info(f"✅ Processed {total_written} QAMR examples saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
