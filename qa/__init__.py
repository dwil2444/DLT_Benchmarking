from typing import Type
from qa.base_prompter import BasePrompter
from qa.quoref_prompter import QuorefPrompter
from qa.qasrl_prompter import QASRLPrompter
from qa.squad_prompter import SquadPrompter
from qa.drop_prompter import DropPrompter
from qa.sciqa_prompter import ScienceQAPrompter
from qa.qamr_prompter import QAMRPrompter
from qa.hotpotqa_prompter import HotPotQAPrompter
from qa.newsqa_prompter import NewsQAPrompter
from qa.cosmosqa_prompter import CosmosQAPrompter
from qa.cola_prompter import CoLAPrompter
from qa.supergpqaprompter import SuperGPQAPrompter


PROMPTER_REGISTRY: dict[str, Type[BasePrompter]] = {
    "cola" : CoLAPrompter,
    "cosmosqa": CosmosQAPrompter,
    "drop": DropPrompter,
    "hotpotqa": HotPotQAPrompter,
    "newsqa": NewsQAPrompter,
    "qamr": QAMRPrompter,
    "qasrl": QASRLPrompter,
    "quoref": QuorefPrompter,
    "sciqa": ScienceQAPrompter,
    "squad": SquadPrompter,
    "supergpqa": SuperGPQAPrompter,
}


def get_prompter(input_json: str, model_name: str, kshot: int = 0, is_large_model: bool = False) -> BasePrompter:
    fname = input_json.lower()
    for key, cls in PROMPTER_REGISTRY.items():
        if key in fname:
            return cls(model_name, kshot=kshot, is_large_model=is_large_model)
    raise ValueError(f"No matching prompter found for: {input_json}")
