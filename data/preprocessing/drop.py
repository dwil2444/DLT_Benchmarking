#!/usr/bin/env python3
"""
Preprocess the DROP dataset into an instruction-based JSON format.

Example usage:
    python preprocess_drop.py --outfname data/drop/eval.json --split validation
"""

import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def extract_answers(ans_dict):
    """
    Extract possible gold answers from a single DROP answer dict.

    Handles:
      - number answers
      - date answers
      - span text answers
    """
    answers = []

    # Text spans (typical case)
    spans = ans_dict.get("spans", [])
    if isinstance(spans, list) and spans:
        answers.extend([s for s in spans if s.strip()])

    # Numbers
    number = ans_dict.get("number", "")
    if number and str(number).strip():
        answers.append(str(number).strip())

    # Dates
    date = ans_dict.get("date", {})
    if isinstance(date, dict):
        parts = [date.get(k, "") for k in ("day", "month", "year") if date.get(k)]
        if parts:
            answers.append(" ".join(parts))

    # Fallback
    if not answers:
        answers = [""]

    return answers


def main(outfname: str = "data/drop/eval.json",
         split: str = "validation"):
    """Preprocess the DROP dataset into an instruction-based JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset = load_dataset("EleutherAI/drop", trust_remote_code=True)

    with open(outfname, "w", encoding="utf-8") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing DROP")):
            passage = example["passage"]
            question = example["question"]
            answers = extract_answers(example["answer"])

            entry = {
                "id": f"drop-{i:05d}",
                "instruction": (
                    "Answer the question based on the given passage. "
                    "Return the answer as a short span, number, or date "
                    "in JSON format: { \"answer\": \"<span or number>\" }."
                ),
                "context": passage,
                "question": question,
                "gold_answers": answers
            }

            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
