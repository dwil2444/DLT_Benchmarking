#!/usr/bin/env python3
import json
from pathlib import Path
from typing import Dict, Any
import fire
import evaluate
from utils.logger import CustomLogger

logger = CustomLogger(__name__)


def evaluate_qasrl(
    json_path: str,
    model_name: str = "llama"
) -> Dict[str, Any]:
    """
    Evaluate EM and F1 on a JSON/JSONL file of QA-SRL model responses
    using HuggingFace's SQuAD metric (adapted for span-free answers).

    Args:
        json_path (str): Path to the JSON/JSONL file with records containing:
                         - "id": str
                         - "question": str
                         - "gold_answer": List[str]
                         - "model_response": str
        model_name (str): Name of the model (for logging).

    Returns:
        Dict[str, Any]: Dictionary containing "exact_match" and "f1" scores.
    """
    path = Path(json_path)
    text = path.read_text(encoding="utf-8")

    # Load JSON or JSONL
    if text.lstrip().startswith("["):
        data = json.loads(text)
    else:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]

    if not isinstance(data, list):
        raise ValueError("Input file must be a JSON array or JSONL")

    # Prepare predictions and references
    predictions = [
        {
            "id": rec["id"],
            "prediction_text": rec.get("model_response", "").strip()
        }
        for rec in data
    ]
    references = [
        {
            "id": rec["id"],
            "answers": {
                # QA-SRL gold answers are already string spans, not offsets
                "text": rec.get("gold_answer", []),
                "answer_start": [0] * len(rec.get("gold_answer", []))
            },
        }
        for rec in data
    ]

    # Evaluate using HuggingFace's SQuAD metric
    squad_metric = evaluate.load("squad")
    results = squad_metric.compute(predictions=predictions, references=references)

    # Logging
    logger.info(f"Evaluated {len(data)} QA-SRL examples on model '{model_name}'")
    logger.info(f"Exact Match (EM): {results['exact_match']:.2f}")
    logger.info(f"F1 Score: {results['f1']:.2f}")

    return results


if __name__ == "__main__":
    fire.Fire(evaluate_qasrl)
