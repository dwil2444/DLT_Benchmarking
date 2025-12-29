import spacy
from typing import Dict

# ------------------------------------------------------------------
# Shared spaCy loading for all complexity metrics
# ------------------------------------------------------------------

SPACY_MODELS: Dict[str, str] = {
    "en": "en_core_web_sm",
    "fr": "fr_core_news_sm",
    "de": "de_core_news_sm",
    "it": "it_core_news_sm",
}


_NLP_CACHE: Dict[str, "spacy.language.Language"] = {}


def get_nlp(lang: str = "en") -> "spacy.language.Language":
    """
    Load (and cache) a spaCy pipeline for the given language.

    Supported languages:
        en, fr, de, it

    Args:
        lang (str): Language code. Defaults to "en".

    Returns:
        spaCy Language pipeline.
    """
    if lang is None:
        lang = "en"
    lang = lang.lower()

    if lang not in SPACY_MODELS:
        raise ValueError(
            f"Unsupported language '{lang}'. "
            f"Supported: {sorted(SPACY_MODELS.keys())}"
        )

    if lang not in _NLP_CACHE:
        _NLP_CACHE[lang] = spacy.load(SPACY_MODELS[lang])

    return _NLP_CACHE[lang]


__all__ = ["get_nlp"]
