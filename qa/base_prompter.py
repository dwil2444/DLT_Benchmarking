from abc import ABC, abstractmethod
from typing import Any, List, Dict

class BasePrompter(ABC):
    """Abstract base class for all dataset-specific prompters."""

    def __init__(self, model_name: str, kshot: int = 0):
        self.model_name = model_name
        self.kshot = kshot

    @abstractmethod
    def format_result(self, example,
                      response: str,
                      entropy: float,
                      perplexity: float,
                      pseudo_perplexity: float) -> dict:
        """Convert example + model outputs into a standardized result dict."""
        pass

    @abstractmethod
    def build_prompt(self, example) -> List[Dict[str, str]]:
        pass

    @abstractmethod
    def run(self, example, max_new_tokens: int = 128, temperature: float = None) -> str:
        pass

    @abstractmethod
    def compute_entropy(self, example) -> float:
        pass

    @abstractmethod
    def compute_generation_entropy(self, example) -> float:
        pass

    @abstractmethod
    def parse_qa_response(self, raw_response: str) -> str:
        pass


    @abstractmethod
    def compute_perplexity(self, example) -> float:
        pass


    @abstractmethod
    def compute_pseudo_perplexity(self, example) -> float:
        pass