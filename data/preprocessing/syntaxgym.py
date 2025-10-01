#!/usr/bin/env python3
import json
import os
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def main(outfname: str = "data/syntaxgym/merged.json"):
    """
    Preprocess the SyntaxGym dataset by merging suite metadata (regions, predictions)
    with sentence text. Produces a JSON array with each entry containing:
        - id: unique identifier
        - suite: name of the syntactic phenomenon (suite)
        - item_number: item index within the suite
        - condition_name: condition label (e.g. 'plaus', 'implaus')
        - sentence: the condition's sentence text
        - regions: list of region tokens for that condition
        - predictions: expected surprisal comparison formula(s)
    """

    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    # Load datasets
    ds_meta = load_dataset("cpllab/syntaxgym", split="test").to_pandas()
    ds_sents = load_dataset("cpllab/syntaxgym_sentences", split="train").to_pandas()

    # Align column names for merging
    ds_meta = ds_meta.rename(columns={"suite_name": "suite"})

    # Merge on suite + item_number
    merged = ds_sents.merge(ds_meta,
                            on=["suite", "item_number"],
                            how="inner")

    with open(outfname, "w") as fout:
        fout.write("[\n")

        for i, row in enumerate(tqdm(merged.to_dict(orient="records"),
                                     desc="Processing SyntaxGym")):
            # Convert to JSON-serializable types
            preds = row.get("predictions", [])
            if hasattr(preds, "tolist"):
                preds = preds.tolist()
            regions = row.get("conditions").get("regions", [])
            if hasattr(regions, "tolist"):
                regions = regions.tolist()

            entry = {
                "id": f"{row['suite']}-{row['item_number']:04d}-{row['condition']}",
                "suite": row["suite"],
                "item_number": row["item_number"],
                "condition_name": row["condition"],
                "sentence": row["sentence"],
                "regions": regions,
                "predictions": preds,
            }

            json.dump(entry, fout, indent=4, ensure_ascii=False)

            if i < len(merged) - 1:
                fout.write(",\n")

        fout.write("\n]")

    logger.info(f"Processed dataset saved to {outfname}")


if __name__ == "__main__":
    fire.Fire(main)
