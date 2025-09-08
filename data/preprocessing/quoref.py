import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger
logger = CustomLogger(__name__).logger


def main(outfname: str = "data/quoref/eval.json",
         split: str = "validation"):
    """Preprocess the Quoref dataset into an instruction-based JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset = load_dataset("allenai/quoref", trust_remote_code=True)

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing Quoref")):
            logger.info(example)

            context = example["context"]
            question = example["question"]
            answers = example["answers"]["text"]

            entry = {
                "id": f"quoref-{i:04d}",
                "instruction": (
                    "Answer the question based on the given context. "
                    "Return the answer as a short span from the context in JSON format: "
                    "{ \"answer\": \"<span>\" }."
                ),
                "context": context,
                "question": question,
                "gold_answers": answers
            }

            # prevent the escaping of non-ASCII characters
            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
