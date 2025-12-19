from typing import Type
from qa.base_prompter import BasePrompter
from batched_qa.supergpqaprompter import SuperGPQAPrompter
from batched_qa.gsm8kprompter import GSM8KPrompter
from batched_qa.mmlu_prompter import MMLUPrompter
from batched_qa.bbhprompter import BBHPrompter


PROMPTER_REGISTRY: dict[str, Type[BasePrompter]] = {
    "supergpqa": SuperGPQAPrompter,
    "gsm8k": GSM8KPrompter,
    "mmlu": MMLUPrompter,
    "bbh": BBHPrompter,
}


def get_prompter(input_json: str, model_name: str, kshot: int = 0, is_large_model: bool = False) -> BasePrompter:
    fname = input_json.lower()
    for key, cls in PROMPTER_REGISTRY.items():
        if key in fname:
            return cls(model_name, kshot=kshot, is_large_model=is_large_model)
    raise ValueError(f"No matching prompter found for: {input_json}")
