#!/usr/bin/env python3
"""
CosmosQAPrompter

Dataset-specific prompter for the CosmosQA dataset.
Inherits from QuorefPrompter since both share the same extractive QA format.

This class reformats examples from the CosmosQA dataset into standardized
instruction-based prompts for LLMs, compatible with Quoref-style inputs.
"""
import re
from qa.promptbuilder import ChatPromptBuilder
from qa.quoref_prompter import QuorefPrompter
from utils.logger import CustomLogger
from typing import Dict, List, Union
from qa.base_prompter import BasePrompter


logger = CustomLogger(__name__).logger


class CosmosQAPrompter(QuorefPrompter):
    """
    Prompter for CosmosQA — inherits base logic from QuorefPrompter.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot, is_large_model)
        logger.info(f"Initialized CosmosQAPrompter with model: {model_name}")

    # -------------------------------------------------------------------------
    # Optional: Override build_prompt() for clearer style or normalization
    # -------------------------------------------------------------------------
    def build_prompt(self, example) -> List[Dict[str, str]]:
        pb = ChatPromptBuilder(allow_system=self.allow_system)
        if self.allow_system:
            pb.system(example.instruction + "\n")
            pb.user(
                f"Context:\n{example.context}\n\n"
                f"Question:\n{example.question}\n"
            )
        else:
            pb.user(
                example.instruction + "\n\n"
                                      f"Context:\n{example.context}\n\n"
                                      f"Question:\n{example.question}"
            )
        if self.kshot > 0:
            pass  # TODO: ICL support

        return pb.build()