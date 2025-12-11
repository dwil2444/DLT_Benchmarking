#!/usr/bin/env python3
import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(outfname: str = "data/mmlu/eval.json",
         split: str = "test"):
    """
    Preprocess the MMLU dataset (test split) into your instruction format.
    Converts list of choices → {"A": ..., "B": ..., ...}.
    Gold answer is determined via the integer index in example["answer"].
    """

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    # MMLU "all" configuration groups all subjects
    dataset = load_dataset("cais/mmlu", "all", trust_remote_code=True)

    if split not in dataset:
        raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc=f"Processing MMLU ({split})")):
            # --- Correct field: "choices" ---
            raw_choices = example["choices"]

            # Convert to labeled dict {"A": choice0, "B": choice1, ...}
            options = {chr(ord('A') + j): choice for j, choice in enumerate(raw_choices)}

            # Gold answer is an index into the choices list
            gold_letter = chr(ord("A") + example["answer"])
            gold_answer = raw_choices[example["answer"]]

            entry = {
                "id": f"mmlu-{i:05d}",

                "instruction": (
                    "Answer the following multiple-choice question. "
                    "Return the answer in JSON format: { \"answer\": \"<option_letter>\" }."
                ),

                "question": example["question"],
                "options": options,

                # Gold labels
                "gold_answer_letter": gold_letter,
                "gold_answer": gold_answer,

                # Metadata
                "subject": example["subject"],
            }

            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed MMLU dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
