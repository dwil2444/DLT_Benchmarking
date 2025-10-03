import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(outfname: str = "data/squad/eval.json",
         split: str = "validation",
         version: str = "v1"):
    """
    Preprocess the SQuAD dataset into an instruction-based JSON format.

    Args:
        outfname (str): Output JSON file path.
        split (str): Dataset split to use (train or validation).
        version (str): "v1" for SQuAD v1.1, "v2" for SQuAD v2.0.
    """

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset_name = "squad" if version == "v1" else "squad_v2"
    dataset = load_dataset(dataset_name, trust_remote_code=True)

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc=f"Processing {dataset_name}")):
            logger.info(example)

            context = example["context"]
            question = example["question"]
            answers = example["answers"]["text"]

            entry = {
                "id": f"{dataset_name}-{i:06d}",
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
