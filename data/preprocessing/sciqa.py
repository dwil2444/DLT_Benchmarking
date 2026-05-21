#!/usr/bin/env python3
"""
Preprocess the ScienceQA dataset into an instruction-based JSON format.

Example usage:
    python data/preprocessing/sciqa.py --outfname data/sciqa/eval.json --split validation
"""

import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(
    outfname: str = "data/sciqa/eval.json",
    split: str = "validation"
):
    """Preprocess the ScienceQA dataset into an instruction-based JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    # Load dataset (Hugging Face repo: derek-thomas/ScienceQA)
    dataset = load_dataset("derek-thomas/ScienceQA", trust_remote_code=True)
    allowed_tasks = {"closed choice", "true-or false", "yes or no"}
    retained = 0
    skipped_with_images = 0
    skipped_invalid = 0

    with open(outfname, "w", encoding="utf-8") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing ScienceQA")):
            if example.get("image") is not None:
                skipped_with_images += 1
                continue

            task = example.get("task")
            if task not in allowed_tasks:
                skipped_invalid += 1
                continue

            # Combine lecture + hint to form a text-only context.
            lecture = example.get("lecture", "") or ""
            hint = example.get("hint", "") or ""
            context = lecture.strip()
            if hint:
                context += ("\nHint: " + hint.strip()) if context else ("Hint: " + hint.strip())

            question = example.get("question", "").strip()
            choices = example.get("choices", [])
            answer_idx = example.get("answer", None)

            if not (
                isinstance(choices, list)
                and isinstance(answer_idx, int)
                and 0 <= answer_idx < len(choices)
            ):
                skipped_invalid += 1
                continue

            gold_answer = choices[answer_idx]

            entry = {
                "id": f"scienceqa-{i:05d}",
                "instruction": (
                    "Answer the ScienceQA question using the provided context and choices. "
                    "Return the answer in JSON format as the integer index of the correct choice: "
                    "{ \"answer\": <choice_index> }."
                ),
                "context": context,
                "question": question,
                "options": choices,
                "gold_answer_index": answer_idx,
                "gold_answer": gold_answer,
                "task": task,
            }

            # Write JSON entry
            if retained > 0:
                fout.write(",\n")
            json.dump(entry, fout, indent=4, ensure_ascii=False)
            retained += 1

        fout.write("\n]")

    logger.info(
        f"Processed dataset saved to {outfname}. "
        f"Retained {retained}; skipped {skipped_with_images} with images; "
        f"skipped {skipped_invalid} invalid/task-mismatched examples."
    )


if __name__ == "__main__":
    fire.Fire(main)
