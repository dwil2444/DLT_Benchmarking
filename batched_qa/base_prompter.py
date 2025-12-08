# qa/base_prompter.py
from typing import List, Any
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


class BasePrompter:
    """
    Base class for all prompters.
    Subclasses should override:
        - build_prompt(example)
        - run(example)
        - compute_generation_entropy(example)
        - compute_surprisal(example)
    They may optionally override batch versions for speed.
    """

    def __init__(self, model_name: str, kshot: int = 0):
        self.model_name = model_name
        self.kshot = kshot

    # ============================================================
    # SINGLE-EXAMPLE API (required)
    # ============================================================
    def build_prompt(self, example):
        raise NotImplementedError

    def run(self, example, max_new_tokens=1024, temperature=None):
        raise NotImplementedError

    def compute_generation_entropy(self, example):
        raise NotImplementedError

    def compute_surprisal(self, example):
        raise NotImplementedError

    def parse_qa_response(self, raw: str):
        raise NotImplementedError

    def format_result(self, example, response, entropy, surprisal):
        raise NotImplementedError

    # ============================================================
    # BATCH API (optional to override)
    # Default implementation falls back to per-example calls.
    # ============================================================

    def run_batch(self, examples: List[Any],
                  max_new_tokens: int = 1024,
                  temperature=None) -> List[str]:
        """
        Default slow fallback: call run() one-by-one.
        Subclasses should override for GPU batching.
        """
        logger.warning("run_batch() not implemented; falling back to single-example calls")
        return [
            self.run(ex, max_new_tokens=max_new_tokens, temperature=temperature)
            for ex in examples
        ]

    def compute_generation_entropy_batch(self, examples: List[Any]) -> List[float]:
        """
        Default slow fallback: call compute_generation_entropy() per example.
        """
        logger.warning("compute_generation_entropy_batch() not implemented; falling back")
        return [self.compute_generation_entropy(ex) for ex in examples]

    def compute_surprisal_batch(self, examples: List[Any],
                                max_new_tokens: int = 128,
                                num_beams: int = 1) -> List[float]:
        """
        Default slow fallback.
        """
        logger.warning("compute_surprisal_batch() not implemented; falling back")
        return [
            self.compute_surprisal(ex,
                                   max_new_tokens=max_new_tokens,
                                   num_beams=num_beams)
            for ex in examples
        ]
