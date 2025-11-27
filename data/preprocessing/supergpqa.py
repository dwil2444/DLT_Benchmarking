import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(outfname: str = "data/supergpqa/eval.json",
         split: str = "test"):
    """
    Preprocess the SuperGPQA dataset into an instruction-based JSON format.
    Options are converted from a list to an explicit {A: ..., B: ..., ...} mapping.
    """
    split = "train"
    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    # Load dataset
    dataset = load_dataset("m-a-p/SuperGPQA", trust_remote_code=True)

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing SuperGPQA")):
            logger.info(example)

            # Convert list of options into {"A": text, "B": text, ...}
            raw_options = example["options"]
            options = {chr(ord('A') + j): opt for j, opt in enumerate(raw_options)}

            entry = {
                "id": f"supergpqa-{i:04d}",
                "instruction": (
                    "Answer the multiple-choice question based on the given context. "
                    "Return the answer in JSON format: { \"answer\": \"<option_letter>\" }."
                ),

                "question": example["question"],
                "options": options,

                # gold answers
                "gold_answer_letter": example["answer_letter"],
                "gold_answer": example["answer"],

                # metadata
                "uuid": example["uuid"],
                "discipline": example["discipline"],
                "field": example["field"],
                "subfield": example["subfield"],
                "difficulty": example["difficulty"],
                "is_calculation": example["is_calculation"]
            }

            # write JSON object
            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
