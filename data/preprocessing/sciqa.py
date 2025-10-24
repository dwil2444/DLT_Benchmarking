#!/usr/bin/env python3
"""
Preprocess the ScienceQA dataset into an instruction-based JSON format.

Example usage:
    python preprocess_scienceqa.py --outfname data/scienceqa/eval.json --split validation
"""

import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(
    outfname: str = "data/scienceqa/eval.json",
    split: str = "validation"
):
    """Preprocess the ScienceQA dataset into an instruction-based JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    # Load dataset (Hugging Face repo: derek-thomas/ScienceQA)
    dataset = load_dataset("derek-thomas/ScienceQA", trust_remote_code=True)

    with open(outfname, "w", encoding="utf-8") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing ScienceQA")):
            # Combine lecture + hint to form a 'context'
            lecture = example.get("lecture", "") or ""
            hint = example.get("hint", "") or ""
            context = lecture.strip()
            if hint:
                context += (" " + hint.strip())

            question = example.get("question", "").strip()
            choices = example.get("choices", [])
            answer_idx = example.get("answer", None)

            # Extract the gold answer text (from multiple choice)
            if (
                isinstance(answer_idx, int)
                and 0 <= answer_idx < len(choices)
                and isinstance(choices[answer_idx], str)
            ):
                gold_answer = choices[answer_idx]
            else:
                gold_answer = ""

            entry = {
                "id": f"scienceqa-{i:05d}",
                "instruction": (
                    "Answer the question based on the given context. "
                    "Return the answer as a short span from the context in JSON format: "
                    "{ \"answer\": \"<span>\" }."
                ),
                "context": context,
                "question": question,
                "gold_answers": [gold_answer],
            }

            # Write JSON entry
            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
