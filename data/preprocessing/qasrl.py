import json
import os
import fire
import re
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger
logger = CustomLogger(__name__).logger




def clean_question(q):
    # if it's tokenized into a list, join first
    if isinstance(q, list):
        q = " ".join(q)
    # remove underscores and extra spaces
    q = re.sub(r"_+", "", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def main(outfname: str = "data/qasrl2020/eval.json",
         split: str = "validation"):
    """Preprocess the QA-SRL 2020 dataset into an instruction-based JSON format."""

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset = load_dataset("biu-nlp/qa_srl2020")

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset[split], desc="Processing QA-SRL 2020")):
            logger.info(example)

            sentence = example["sentence"]
            predicate = example["predicate"]
            question = clean_question(" ".join(example["question"]) if isinstance(example["question"], list) else example["question"])
            answers = example["answers"]

            entry = {
                "id": f"qasrl-{i:04d}",
                "instruction": (
                    "Given a sentence and a target predicate, answer the semantic role "
                    "question by extracting the correct span from the sentence. "
                    "Return the answer in JSON format: { \"answer\": \"<span>\" }."
                ),
                "sentence": sentence,
                "predicate": predicate,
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
