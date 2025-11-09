import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger
logger = CustomLogger(__name__).logger


def main(outfname: str = "data/cola/eval.json",
         split: str = "train"):
    """Preprocess the CoLa dataset into an instruction-based JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset = load_dataset("nyu-mll/glue", "cola", trust_remote_code=True)

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing CoLa")):
            logger.info(example)

            sentence = example["sentence"]
            ground_truth_label = str(example["label"])
            sentence_id = str(example["idx"])

            entry = {
                "id" : sentence_id,
                "instruction"  : ("State whether the following sentence is a grammatical English sentence. "
                                  "If the sentence is grammatical, output 1. Else if the sentence is ungrammatical, output 0. "
                                  "Return your answer in JSON format: "
                                  "{ \"answer\": \"your output\" }."
                                  ),
                "question" : sentence,
                "ground_truth_label" : ground_truth_label
            }

            # prevent the escaping of non-ASCII characters
            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset[split]) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
