import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(outfname: str = "data/gam8k/eval.json",
         split: str = "test"):
    """
    Preprocess the GSM8K dataset into an instruction-based JSON format.
    Options are converted from a list to an explicit {A: ..., B: ..., ...} mapping.
    """
    split = "test"
    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    # Load dataset
    dataset = load_dataset("openai/gsm8k", "main", trust_remote_code=True)

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing GSM8K")):
            logger.info(example)

            question = example["question"]
            answer = example["answer"].split("\n####")[1].replace(",", "").strip() #get rid of commas in large numbers

            entry = {
                "id": f"gsm8k-{i:04d}",
                "instruction": (
                    "Solve the following math problem step by step and then "
                    "return your answer in JSON format: { \"answer\": \"<your answer>\" }."
                ),

                "question": question,
                "gold_answer": answer,
            }

            # write JSON object
            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
