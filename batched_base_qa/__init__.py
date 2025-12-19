from typing import Type
from qa.base_prompter import BasePrompter
from batched_base_qa.supergpqaprompter import SuperGPQABatchedPrompter
from batched_base_qa.gsm8kprompter import GSM8KBatchedPrompter
from batched_base_qa.mmluprompter import MMLUBatchedPrompter
from batched_base_qa.bbhprompter import BBHBatchedPrompter


PROMPTER_REGISTRY: dict[str, Type[BasePrompter]] = {
    "supergpqa": SuperGPQABatchedPrompter,
    "gsm8k": GSM8KBatchedPrompter,
    "mmlu": MMLUBatchedPrompter,
    "bbh": BBHBatchedPrompter,
}


def get_prompter(input_json: str, model_name: str, kshot: int = 0, is_large_model: bool = False) -> BasePrompter:
    fname = input_json.lower()
    for key, cls in PROMPTER_REGISTRY.items():
        if key in fname:
            return cls(model_name, kshot=kshot, is_large_model=is_large_model)
    raise ValueError(f"No matching prompter found for: {input_json}")
