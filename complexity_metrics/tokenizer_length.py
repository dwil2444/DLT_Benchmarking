from transformers import AutoTokenizer
from functools import lru_cache


@lru_cache(maxsize=1)
def get_tokenizer(model_name: str):
    """Load and cache the tokenizer for reuse."""
    return AutoTokenizer.from_pretrained(model_name,
                                         use_fast=True,
                                         local_files_only=True)


def compute_tokenizer_length(text: str, model_name: str) -> int:
    """
    Compute tokenized length using the specified model's tokenizer.
    Falls back to whitespace count if tokenization fails.
    """
    try:
        tokenizer = get_tokenizer(model_name)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    except Exception:
        return len(text.split())
