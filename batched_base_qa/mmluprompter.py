# batched_base_qa/mmluprompter.py

import re
import math
import torch
import torch.nn.functional as F
import torch.special
from typing import List

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from utils.logger import CustomLogger
from utils.misc import GetDevice

from batched_base_qa.base_prompter import BatchedBaseQAPrompter


logger = CustomLogger(__name__).logger


class MMLUBatchedPrompter(BatchedBaseQAPrompter):
    """
    Prompter for MMLU dataset using base (pre-alignment) models with batching.
    Uses plain-text prompts similar to other base prompters.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot, is_large_model)

    # ----------------------------------------------------
    # PROMPT BUILDING (PLAIN TEXT)
    # ----------------------------------------------------
    def build_prompt(self, example) -> str:
        instruction = example.instruction if hasattr(example, "instruction") else ""

        opts = "\n".join(f"{k}. {v}" for k, v in (getattr(example, "options", {}) or {}).items())

        prompt = (
            f"{instruction}\n\n"
            f"Question:\n{example.question}\n\n"
            f"Options:\n{opts}\n\n"
            f"Answer:"
        )
        return prompt

    # Parsing
    def parse_qa_response(self, raw: str) -> str:
        raw = raw.strip()

        m = re.search(r'["\']answer["\']\s*:\s*["\']([A-Za-z])["\']', raw)
        if m:
            return m.group(1).upper()

        m = re.search(r'\b([A-Fa-f])\b', raw)
        if m:
            return m.group(1).upper()

        return raw.upper()

    def format_result(self, example, response: str, entropy: float, surprisal: float) -> dict:
        return {
            "id": getattr(example, "uuid", None) or getattr(example, "id", None),
            "question": example.question,
            "options": getattr(example, "options", {}),
            "gold_answer": getattr(example, "gold_answer_letter", None) or getattr(example, "gold_answer", None),
            "subject": getattr(example, "subject", None),
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }
