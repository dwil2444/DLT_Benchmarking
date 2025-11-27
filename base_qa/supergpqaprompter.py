# base_qa/supergpqa_base_prompter.py

import re
import math
import torch
import torch.special
import torch.nn.functional as F
from typing import List, Dict

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from utils.logger import CustomLogger
from utils.misc import GetDevice

from base_qa.base_prompter import BasePrompter
from base_qa.promptbuilder import PlainPromptBuilder


logger = CustomLogger(__name__).logger


class SuperGPQABasePrompter(BasePrompter):
    """
    Prompter for SuperGPQA using *base* (pre-RLHF) models.
    Uses plain-text prompts without system/user roles.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if is_large_model:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype="float16"
            )
        else:
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quant_config,
        )

        self.model.eval()
        self.device = GetDevice()

    # ----------------------------------------------------
    #                PROMPT BUILDING (PLAIN TEXT)
    # ----------------------------------------------------
    def build_prompt(self, example) -> str:
        """
        Build a plain-text prompt for base models.

        Structure:
            <instruction>

            Question:
            <question>

            Options:
            A. ...
            B. ...
            ...

            Answer:
        """
        pb = PlainPromptBuilder()

        pb.add_instruction(example.instruction)
        pb.add_question(example.question)

        # Options block uses add_raw_text()
        opts = "\n".join(f"{k}. {v}" for k, v in example.options.items())
        pb.add_raw_text(f"Options:\n{opts}")

        pb.add_answer_tag()
        return pb.build()

    # ----------------------------------------------------
    #                        RUN
    # ----------------------------------------------------
    @torch.no_grad()
    def run(self, example, max_new_tokens=128, temperature=None) -> str:
        prompt = self.build_prompt(example)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )

        gen_tokens = outputs[0][enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

    # ----------------------------------------------------
    #                      ENTROPY
    # ----------------------------------------------------
    @torch.no_grad()
    def compute_generation_entropy(
        self,
        example,
        max_new_tokens: int = 128,
        num_beams: int = 1,
        use_peak: bool = True
    ) -> float:

        prompt = self.build_prompt(example)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.eos_token_id
        )

        gen_ids = outputs.sequences[:, enc["input_ids"].shape[1]:][0]
        entropies = []

        for step_logits, tok_id in zip(outputs.scores, gen_ids):
            if tok_id == self.tokenizer.eos_token_id:
                continue

            probs = F.softmax(step_logits, dim=-1)
            ent = torch.sum(torch.special.entr(probs), dim=-1) / math.log(2)
            entropies.append(ent.item())

        if not entropies:
            return 0.0

        return max(entropies) if use_peak else sum(entropies) / len(entropies)

    # ----------------------------------------------------
    #                     SURPRISAL
    # ----------------------------------------------------
    @torch.no_grad()
    def compute_surprisal(
        self,
        example,
        max_new_tokens: int = 128,
        num_beams: int = 1
    ) -> float:

        prompt = self.build_prompt(example)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.eos_token_id
        )

        gen_ids = outputs.sequences[:, enc["input_ids"].shape[1]:][0]
        surprisals = []

        for step_logits, tok_id in zip(outputs.scores, gen_ids):
            if tok_id == self.tokenizer.eos_token_id:
                continue

            probs = F.softmax(step_logits, dim=-1)[0]
            p = probs[tok_id].item()
            surprisals.append(-math.log2(p + 1e-12))

        return max(surprisals) if surprisals else 0.0

    # ----------------------------------------------------
    #                PARSE OUTPUT
    # ----------------------------------------------------
    def parse_qa_response(self, raw: str) -> str:
        raw = raw.strip()

        # JSON style
        m = re.search(r'["\']answer["\']\s*:\s*["\']([A-Za-z])["\']', raw)
        if m:
            return m.group(1).upper()

        # A-F letter
        m = re.search(r'\b([A-Fa-f])\b', raw)
        if m:
            return m.group(1).upper()

        return raw.upper()

    # ----------------------------------------------------
    #                SAVE RESULT
    # ----------------------------------------------------
    def format_result(self,
                      example,
                      response: str,
                      entropy: float,
                      surprisal: float) -> dict:

        return {
            "id": example.uuid,
            "question": example.question,
            "options": example.options,
            "gold_answer": example.gold_answer_letter,

            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,

            # metadata
            "discipline": example.discipline,
            "field": example.field,
            "subfield": example.subfield,
            "difficulty": example.difficulty,
            "is_calculation": example.is_calculation,
        }
