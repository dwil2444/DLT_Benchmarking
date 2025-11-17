# base_qa_prompter.py
import re
import math
import torch
import torch.nn.functional as F
import torch.special
from typing import Dict, List, Union

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from utils.logger import CustomLogger
from utils.misc import GetDevice
from qa.base_prompter import BasePrompter


logger = CustomLogger(__name__).logger


class BaseQAPrompter(BasePrompter):
    """
    Prompter for *base* (pre-alignment) LMs.
    Uses plain-text prompts without system/user roles or chat templates.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Quantization setup
        if is_large_model:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype="float16",
            )
        else:
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        # Model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quant_config
        )
        self.model.eval()
        self.device = GetDevice()

    # ---------------------------
    #       PROMPT BUILDING
    # ---------------------------
    def build_prompt(self, example) -> str:
        """
        Build a plain-text prompt for base (non-instruct) models.
        No chat templates, no system messages.
        """
        instruction = example.instruction if hasattr(example, "instruction") else ""
        prompt = (
            f"{instruction}\n\n"
            f"Context:\n{example.context}\n\n"
            f"Question:\n{example.question}\n\n"
            f"Answer:"
        )
        return prompt

    # ---------------------------
    #       GENERATION
    # ---------------------------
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
        gen = outputs[0][enc["input_ids"].shape[-1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True)

    # ---------------------------
    #       ENTROPY
    # ---------------------------
    @torch.no_grad()
    def compute_generation_entropy(
        self, example, max_new_tokens: int = 128, num_beams: int = 1, use_peak: bool = True
    ) -> float:

        prompt = self.build_prompt(example)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.tokenizer.eos_token_id
        )

        gen_ids = outputs.sequences[:, enc["input_ids"].shape[1]:][0]
        step_entropies = []

        for step_logits, tok_id in zip(outputs.scores, gen_ids):
            if tok_id == self.tokenizer.eos_token_id:
                continue
            probs = F.softmax(step_logits, dim=-1)
            ent = torch.sum(torch.special.entr(probs), dim=-1) / math.log(2)
            step_entropies.append(ent.item())

        if not step_entropies:
            return 0.0
        return max(step_entropies) if use_peak else sum(step_entropies) / len(step_entropies)

    # ---------------------------
    #       SURPRISAL
    # ---------------------------
    @torch.no_grad()
    def compute_surprisal(self, example, max_new_tokens=128, num_beams: int = 1) -> float:

        prompt = self.build_prompt(example)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            return_dict_in_generate=True,
            output_scores=True,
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

        if not surprisals:
            return 0.0
        return max(surprisals)

    # ---------------------------
    #       RESPONSE PARSING
    # ---------------------------
    def parse_qa_response(self, raw_response: str) -> str:
        """
        Basic extractor for short QA responses.
        """
        match = re.findall(r'"([^"]+)"', raw_response)
        ans = match[-1] if match else raw_response.strip()
        ans = re.sub(r"</?[^>]+>", "", ans)
        return ans.strip()

    # ---------------------------
    #       RESULT PACKAGING
    # ---------------------------
    def format_result(self, example, response: str, entropy: float, surprisal: float) -> dict:
        return {
            "id": example.id,
            "context": example.context,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }
