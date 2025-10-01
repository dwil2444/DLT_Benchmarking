#!/usr/bin/env python3
import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(outfname: str = "data/conll2000/eval.json",
         split: str = "test"):
    """
    Preprocess the CoNLL-2000 dataset into an instruction-based JSON format.
    """

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    dataset = load_dataset("eriktks/conll2000", split=split)

    # Map integer IDs back to string labels
    pos_names = dataset.features["pos_tags"].feature.names
    chunk_names = dataset.features["chunk_tags"].feature.names

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, example in enumerate(tqdm(dataset, desc=f"Processing CoNLL-2000 ({split})")):
            tokens = example["tokens"]
            pos_tags = [pos_names[idx] for idx in example["pos_tags"]]
            chunk_tags = [chunk_names[idx] for idx in example["chunk_tags"]]

            context = " ".join(tokens)

            entry = {
                "id": f"conll2000-{i:04d}",
                "instruction": (
                    "Tag each token in the sentence with its syntactic chunk label "
                    "using the CoNLL-2000 IOB format. "
                    "Use only these tags: B-NP, I-NP, B-VP, I-VP, B-PP, I-PP, or O. "
                    "Output one token per line as: token<TAB>POS<TAB>CHUNK."
                ),
                "context": context,
                "tokens": tokens,
                "pos_tags": pos_tags,
                "gold_answers": chunk_tags
            }

            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(dataset) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
