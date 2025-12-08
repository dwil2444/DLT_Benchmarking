from typing import Type
from qa.base_prompter import BasePrompter
from batched_base_qa.supergpqaprompter import SuperGPQABatchedPrompter


PROMPTER_REGISTRY: dict[str, Type[BasePrompter]] = {
    "supergpqa": SuperGPQABatchedPrompter,
}


def get_prompter(input_json: str, model_name: str, kshot: int = 0, is_large_model: bool = False) -> BasePrompter:
    fname = input_json.lower()
    for key, cls in PROMPTER_REGISTRY.items():
        if key in fname:
            return cls(model_name, kshot=kshot, is_large_model=is_large_model)
    raise ValueError(f"No matching prompter found for: {input_json}")
