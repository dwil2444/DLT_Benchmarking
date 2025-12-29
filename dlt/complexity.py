import json
import spacy
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('pdf')
import seaborn as sns
from scipy.stats import ttest_ind
import pandas as pd
import fire
import random
from typing import List, Dict, Optional
from utils.logger import CustomLogger
from complexity_metrics import get_nlp


logger = CustomLogger(__name__)

REFERENT_POS = {"NOUN", "PROPN", "NUM", "VERB"}




def compute_dlt_complexity_normalized(
    text: str,
    full: bool = False,
    agg: str = None,
    lang: str = "en",
):
    """
    Compute normalized DLT complexity for text.

    Args:
        text (str): Input text (sentence or passage).
        full (bool): Whether to include discourse cost in total.
        agg (str or None): Aggregation strategy for multi-sentence input.
            - None: treat entire text as one unit (default).
            - "mean": average score across sentences.
            - "max": maximum score across sentences.
            - "sum": sum of scores across sentences.
        lang (str): Language code for spaCy parser ("en", "fr", "de", "it").
            Defaults to "en".

    Returns:
        dict: complexity values (normalized_storage, normalized_integration, discourse, total).
              If agg != None, values are aggregated accordingly.
    """
    nlp = get_nlp(lang)
    doc = nlp(text)

    def _compute_for_doc(doc_like):
        token_count = len([t for t in doc_like if t.dep_ != "punct"])
        open_predictions = []
        storage_trace = []
        integration_total = 0
        discourse_total = 0
        referent_count = 0

        for token in doc_like:
            if token.dep_ != "punct":
                start = min(token.i, token.head.i) + 1
                end = max(token.i, token.head.i)
                intervening = doc_like[start:end]

                integration_cost = (
                    sum(1 for tok in intervening if tok.pos_ in REFERENT_POS)
                    + sum(0.5 for tok in intervening if tok.pos_ == "PRON")
                )
                integration_total += integration_cost

                is_referent = token.pos_ in REFERENT_POS
                discourse_total += int(is_referent)
                referent_count += int(is_referent)

                storage_trace.append(len(open_predictions))

                resolved_predictions = []
                for ptype, head in open_predictions:
                    if (
                        (ptype == "expecting_subject" and token.dep_ in {"nsubj", "csubj"} and token.head == head)
                        or (ptype == "expecting_verb" and token.pos_ == "VERB" and token.head == head)
                        or (ptype == "expecting_object" and token.dep_ in {"dobj", "obj"} and token.head == head)
                    ):
                        resolved_predictions.append((ptype, head))

                open_predictions = [p for p in open_predictions if p not in resolved_predictions]

                if token.dep_ in {"mark", "relcl", "acl", "ccomp", "advcl"}:
                    open_predictions.extend([("expecting_subject", token), ("expecting_verb", token)])
                if token.dep_ in {"nsubj", "csubj"}:
                    open_predictions.append(("expecting_verb", token))
                if token.pos_ == "VERB":
                    open_predictions.append(("expecting_object", token))

        max_storage = max(storage_trace) if storage_trace else 0
        normalized_storage = max_storage / token_count if token_count else 0
        normalized_integration = integration_total / referent_count if referent_count else 0
        total = normalized_storage + normalized_integration
        if full:
            total += discourse_total

        return {
            "normalized_storage": normalized_storage,
            "normalized_integration": normalized_integration,
            "discourse": discourse_total,
            "total": total,
        }

    if agg is None:
        # Default: treat entire text as one unit
        return _compute_for_doc(doc)
    else:
        scores = []
        for sent in doc.sents:
            scores.append(_compute_for_doc(sent))

        aggregated = {}
        for key in scores[0].keys():
            vals = [s[key] for s in scores]
            if agg == "mean":
                aggregated[key] = sum(vals) / len(vals)
            elif agg == "max":
                aggregated[key] = max(vals)
            elif agg == "sum":
                aggregated[key] = sum(vals)
            else:
                raise ValueError(f"Unknown agg: {agg}")
        return aggregated


def load_questions(filepath: str) -> List[str]:
    with open(filepath, "r") as f:
        data = json.load(f)
    return [entry["question"] for entry in data]


def analyze_complexity(
    correct_path: str,
    incorrect_path: str,
    control: bool = False,
    output_path: str = None,
    lang: str = "en",
) -> None:
    """
    Compare DLT complexity between correct/incorrect sets, or run a control split.

    Args:
        correct_path: JSON file with [{"question": ...}, ...]
        incorrect_path: JSON file with [{"question": ...}, ...]
        control: If True, random-split correct set into two groups.
        output_path: Where to save the PDF plot.
        lang: Language code ("en", "fr", "de", "it"). Defaults to "en".
    """
    correct_questions = load_questions(correct_path)

    if control:
        random.shuffle(correct_questions)
        mid = len(correct_questions) // 2
        group_a = correct_questions[:mid]
        group_b = correct_questions[mid:]

        scores_a = [compute_dlt_complexity_normalized(q, lang=lang)["total"] for q in group_a]
        scores_b = [compute_dlt_complexity_normalized(q, lang=lang)["total"] for q in group_b]

        df = pd.DataFrame({
            "score": scores_a + scores_b,
            "set": ["Group A"] * len(scores_a) + ["Group B"] * len(scores_b),
        })

        t_stat, p_val = ttest_ind(scores_a, scores_b, equal_var=False)
        logger.info("=== DLT Complexity Control Test (Random Split) ===")
        logger.info(f"Mean (Group A): {sum(scores_a) / len(scores_a):.2f}")
        logger.info(f"Mean (Group B): {sum(scores_b) / len(scores_b):.2f}")

    else:
        incorrect_questions = load_questions(incorrect_path)

        correct_scores = [compute_dlt_complexity_normalized(q, lang=lang)["total"] for q in correct_questions]
        incorrect_scores = [compute_dlt_complexity_normalized(q, lang=lang)["total"] for q in incorrect_questions]

        df = pd.DataFrame({
            "score": correct_scores + incorrect_scores,
            "set": ["correct"] * len(correct_scores) + ["incorrect"] * len(incorrect_scores),
        })

        t_stat, p_val = ttest_ind(correct_scores, incorrect_scores, equal_var=False)
        incorrect = sum(incorrect_scores) / len(incorrect_scores)
        correct = sum(correct_scores) / len(correct_scores)
        delta = incorrect - correct

        logger.info("=== DLT Complexity Comparison ===")
        logger.info(f"Mean (correct):   {correct:.2f}")
        logger.info(f"Mean (incorrect): {incorrect:.2f}")
        logger.info(f"∆ DLT:            {delta:.2f}")

    logger.info(f"T-statistic: {t_stat:.2f}")
    logger.info(f"P-value:     {p_val:.4f}")
    logger.info("=================================")

    sns.set_context("paper", font_scale=1.6)
    sns.set_style("whitegrid")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="set", y="score", hue="set", palette="Set2", width=0.5, legend=False)
    sns.stripplot(data=df, x="set", y="score", color="black", size=2, jitter=True, alpha=0.3)

    mode = "Control" if control else "Model Outcome"
    plt.title(f"DLT Complexity by {mode} ({lang})\nT = {t_stat:.2f}, p = {p_val:.4f}", fontsize=16)
    plt.xlabel("Set", fontsize=20)
    plt.ylabel("DLT Complexity Score", fontsize=20)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    save_path = output_path if output_path else "dlt_complexity_comparison.pdf"
    plt.savefig(save_path, format="pdf")
    plt.close()


if __name__ == "__main__":
    fire.Fire(analyze_complexity)
