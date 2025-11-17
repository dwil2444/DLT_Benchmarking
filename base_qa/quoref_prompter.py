# qa/quoref_base_prompter.py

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


class QuorefPrompter(BasePrompter):
    """
    Prompter for Quoref using *base* (pre-RLHF) models.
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
    #                    PROMPT BUILDING
    # ----------------------------------------------------
    def build_prompt(self, example) -> str:
        """
        Build the plain-text prompt for base models.
        """
        pb = PlainPromptBuilder()
        pb.add_instruction(example.instruction)
        pb.add_context(example.context)
        pb.add_question(example.question)
        pb.add_answer_tag()
        return pb.build()

    # ----------------------------------------------------
    #                     RUN GENERATION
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

        # Slice off the prompt
        gen_tokens = outputs[0][enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

    # ----------------------------------------------------
    #                       ENTROPY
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
    #                      SURPRISAL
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
    #                  RESPONSE PARSING
    # ----------------------------------------------------
    def parse_qa_response(self, raw: str) -> str:
        """
        Extract the short answer span from the raw model output.
        """
        # Try quoted span
        match = re.findall(r'"([^"]+)"', raw)
        if match:
            ans = match[-1]
        else:
            ans = raw.strip()

        ans = re.sub(r"</?[^>]+>", "", ans)  # remove HTML tags
        return ans.strip()

    # ----------------------------------------------------
    #                  FORMAT RESULT
    # ----------------------------------------------------
    def format_result(
        self,
        example,
        response: str,
        entropy: float,
        surprisal: float
    ) -> dict:

        return {
            "id": example.id,
            "context": example.context,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }
