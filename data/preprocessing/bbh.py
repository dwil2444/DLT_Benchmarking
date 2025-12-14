#!/usr/bin/env python3
import json
import os
import re
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger

OPTION_PATTERN = re.compile(r"\(([A-Z])\)\s*(.+)")


def parse_question_and_options(raw_input: str):
    """
    Parse BBH disambiguation_qa input into:
      - question text
      - options dict {A: ..., B: ..., ...}
    """
    lines = raw_input.strip().splitlines()
    question_lines = []
    options = {}

    for line in lines:
        m = OPTION_PATTERN.match(line.strip())
        if m:
            letter, text = m.group(1), m.group(2)
            options[letter] = text.strip()
        else:
            question_lines.append(line)

    question = "\n".join(question_lines).strip()
    return question, options


def main(
    outfname: str = "data/bbh_disambiguation_qa/eval.json",
    split: str = "test",
):
    """
    Preprocess BBH disambiguation_qa into MCQA JSON format.
    """

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset = load_dataset(
        "lukaemon/bbh",
        "disambiguation_qa",
        trust_remote_code=True,
    )

    if split not in dataset:
        raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing BBH disambiguation_qa")):
            raw_input = example["input"]
            target = example["target"].strip()   # e.g. "(A)"

            question, options = parse_question_and_options(raw_input)

            # --- FIX: target is already the label ---
            gold_letter = target.strip("()")
            if gold_letter not in options:
                logger.warning(f"Invalid gold label {target} in example {i}")
                continue

            gold_answer = options[gold_letter]

            entry = {
                "id": f"bbh-disamb-{i:05d}",

                "instruction": (
                    "Answer the following multiple-choice question. "
                    "Return the answer in JSON format: { \"answer\": \"<option_letter>\" }."
                ),

                "question": question,
                "options": options,

                "gold_answer_letter": gold_letter,
                "gold_answer": gold_answer,

                # Metadata
                "benchmark": "bbh",
                "task": "disambiguation_qa",
            }

            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed BBH disambiguation_qa saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
