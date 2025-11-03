#!/usr/bin/env python3
"""
Preprocess the NewsQA dataset by merging the validation and test splits
into a single JSON file in Quoref-style format for downstream QA analysis.

Output format:
[
  {
    "id": "newsqa-00001",
    "instruction": "Answer the question based on the given context. Return the answer as a short span from the context in JSON format: { \"answer\": \"<span>\" }.",
    "context": "...",
    "question": "...",
    "gold_answers": ["..."]
  },
  ...
]
"""

import json
import os
import re
import fire
from tqdm import tqdm
from datasets import load_dataset
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def clean_text(text):
    """Normalize whitespace, Treebank brackets, and remove stray markup."""
    if isinstance(text, list):
        text = " ".join(text)
    text = re.sub(r"_+", "", str(text))
    text = text.replace("-LRB-", "(").replace("-RRB-", ")")
    text = text.replace("-LSB-", "[").replace("-RSB-", "]")
    text = text.replace("-LCB-", "{").replace("-RCB-", "}")
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\t", " ").strip()
    return text



def main(outfname: str = "data/newsqa/eval.json"):
    """Merge NewsQA validation and test splits into one unified Quoref-style JSON."""
    os.makedirs(os.path.dirname(outfname), exist_ok=True)

    logger.info("Loading NewsQA dataset...")
    dataset = load_dataset("data", data_dir="newsqa")

    # Merge validation + test splits
    splits_to_use = []
    for s in ["validation", "test"]:
        if s in dataset:
            splits_to_use.extend(dataset[s])

    logger.info(f"Merging {len(splits_to_use)} total examples from validation + test splits.")

    records = []
    from_text, from_ranges = 0, 0

    for i, ex in enumerate(tqdm(splits_to_use, desc="Processing NewsQA")):
        question = clean_text(ex.get("question", ""))
        story_text = clean_text(ex.get("story_text", ""))
        if not question or not story_text:
            continue

        gold_texts = []
        answers = ex.get("answers", [])

        # ---------------------------------------------------------------------
        # Case 1: Direct text answers (when provided)
        # ---------------------------------------------------------------------
        if isinstance(answers, list):
            for a in answers:
                if isinstance(a, dict) and "text" in a:
                    ans_text = clean_text(a["text"])
                    if ans_text:
                        gold_texts.append(ans_text)
                elif isinstance(a, str) and a.strip():
                    gold_texts.append(clean_text(a))
        if gold_texts:
            from_text += 1

        # ---------------------------------------------------------------------
        # Case 2: Derive from answer_token_ranges if no explicit answers
        # ---------------------------------------------------------------------
        if not gold_texts and ex.get("answer_token_ranges"):
            range_str = ex["answer_token_ranges"]
            tokens = story_text.split()
            spans = []

            try:
                for r in range_str.split(","):
                    r = r.strip()
                    if not r:
                        continue

                    if ":" in r:
                        try:
                            start, end = map(int, r.split(":"))
                            if 0 <= start < len(tokens) and 0 < end <= len(tokens):
                                span = " ".join(tokens[start:end])
                                span = clean_text(span)
                                if span:
                                    spans.append(span)
                        except ValueError:
                            continue
                    else:
                        # single-token index like "9"
                        try:
                            idx = int(r)
                            if 0 <= idx < len(tokens):
                                spans.append(tokens[idx])
                        except ValueError:
                            continue

                if spans:
                    gold_texts.extend(spans)
                    from_ranges += 1
                else:
                    logger.warning(f"No valid spans parsed for example {i}: {range_str}")

            except Exception as e:
                logger.warning(f"Failed to parse token range for example {i}: {e}")

        # ---------------------------------------------------------------------
        # Skip empty examples
        # ---------------------------------------------------------------------
        if not gold_texts:
            continue

        gold_texts = list({g.strip() for g in gold_texts if g.strip()})

        entry = {
            "id": f"newsqa-{i:05d}",
            "instruction": (
                "Answer the question based on the given context. "
                "Return the answer as a short span from the context in JSON format: "
                '{ \"answer\": \"<span>\" }.'
            ),
            "context": story_text,
            "question": question,
            "gold_answers": gold_texts,
        }
        records.append(entry)

    # -------------------------------------------------------------------------
    # Save and summary
    # -------------------------------------------------------------------------
    with open(outfname, "w", encoding="utf-8") as fout:
        json.dump(records, fout, indent=4, ensure_ascii=False)

    total = len(records)
    logger.info(f"✅ Saved {total} NewsQA (val+test merged) examples to {outfname}")
    logger.info(f"   ↳ Derived answers from text:  {from_text}")
    logger.info(f"   ↳ Derived answers from token ranges: {from_ranges}")
    logger.info(f"   ↳ Total usable examples: {total}")


if __name__ == "__main__":
    fire.Fire(main)
