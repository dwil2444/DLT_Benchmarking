# batched_base_qa/bbhprompter.py

import re
import json
import math
import torch
import torch.special
import torch.nn.functional as F
from typing import List, Dict

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from utils.logger import CustomLogger
from utils.misc import GetDevice

from batched_base_qa.base_prompter import BatchedBaseQAPrompter


logger = CustomLogger(__name__).logger


class BBHBatchedPrompter(BatchedBaseQAPrompter):
    """
    Prompter for Big Bench Hard (BBH) using *base* (pre-RLHF) models with batching.
    Uses plain-text prompts without system/user roles.
    Supports GPU-accelerated batch processing.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot, is_large_model)

    # ----------------------------------------------------
    #                PROMPT BUILDING (PLAIN TEXT)
    # ----------------------------------------------------
    def build_prompt(self, example) -> str:
        """
        Build a plain-text prompt for base models for BBH.

        Structure:
            <instruction>

            <question>

            Options:
            A. ...
            B. ...
            C. ...

            Answer:
        """
        instruction = example.instruction if hasattr(example, "instruction") else ""
        
        opts = "\n".join(f"{k}. {v}" for k, v in example.options.items())
        
        prompt = (
            f"{instruction}\n\n"
            f"{example.question}\n"
            f"{opts}\n\n"
            f"Answer:"
        )
        return prompt

    # ============================================================
    # BATCH TOKENIZATION (OVERRIDE FOR PLAIN TEXT)
    # ============================================================
    def _batch_tokenize(self, examples: List) -> Dict[str, torch.Tensor]:
        """Tokenize batch of examples with left padding for plain text."""
        prompts = [self.build_prompt(ex) for ex in examples]

        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=True
        ).to(self.model.device)

        return encoded

    # ============================================================
    # BATCH GENERATION
    # ============================================================
    @torch.no_grad()
    def run_batch(
        self,
        examples: List,
        max_new_tokens: int = 256,
        temperature: float = None
    ) -> List[str]:
        """Batch generation for BBH with base models."""
        data = self._batch_tokenize(examples)
        prompt_length = data["input_ids"].shape[1]

        gen_outputs = self.model.generate(
            input_ids=data["input_ids"],
            attention_mask=data["attention_mask"],
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=[self.tokenizer.eos_token_id],
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        sequences = gen_outputs
        out_texts = []

        for b in range(sequences.size(0)):
            gen_ids = sequences[b][prompt_length:]
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            out_texts.append(decoded)

        return out_texts

    # ============================================================
    # BATCH ENTROPY
    # ============================================================
    @torch.no_grad()
    def compute_generation_entropy_batch(self, examples: List) -> List[float]:
        """Batch entropy computation for BBH base models."""
        data = self._batch_tokenize(examples)

        outputs = self.model.generate(
            **data,
            max_new_tokens=256,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.eos_token_id
        )

        sequences = outputs.sequences
        batch_size = sequences.size(0)
        prompt_length = data["input_ids"].shape[1]
        entropies_list = []

        for b in range(batch_size):
            gen_ids = sequences[b, prompt_length:]
            entropies = []

            for step_logits, tok_id in zip(outputs.scores, gen_ids):
                if tok_id == self.tokenizer.eos_token_id:
                    continue

                probs = F.softmax(step_logits[b], dim=-1)
                ent = torch.sum(torch.special.entr(probs), dim=-1)
                entropies.append(ent.item())

            if not entropies:
                entropies_list.append(0.0)
            else:
                entropies_list.append(max(entropies))

        return entropies_list

    # ============================================================
    # BATCH SURPRISAL
    # ============================================================
    @torch.no_grad()
    def compute_surprisal_batch(
        self,
        examples: List,
        max_new_tokens: int = 256,
        num_beams: int = 1
    ) -> List[float]:
        """Batch surprisal computation for BBH base models."""
        data = self._batch_tokenize(examples)

        outputs = self.model.generate(
            **data,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.eos_token_id
        )

        sequences = outputs.sequences
        batch_size = sequences.size(0)
        prompt_length = data["input_ids"].shape[1]
        surprisals_list = []

        for b in range(batch_size):
            gen_ids = sequences[b, prompt_length:]
            surprisals = []

            for step_logits, tok_id in zip(outputs.scores, gen_ids):
                if tok_id == self.tokenizer.eos_token_id:
                    continue

                probs = F.softmax(step_logits[b], dim=-1)
                p = probs[tok_id].item()
                surprisals.append(-math.log2(p + 1e-12))

            surprisals_list.append(max(surprisals) if surprisals else 0.0)

        return surprisals_list

    # ============================================================
    # PARSING & RESULT FORMAT
    # ============================================================
    def parse_qa_response(self, raw: str) -> str:
        """Parse response to extract answer letter from BBH format."""
        raw = raw.strip()

        # Try to parse JSON format first
        try:
            match = re.search(r'\{[^}]*"answer"\s*:\s*"([A-Za-z])"[^}]*\}', raw)
            if match:
                return match.group(1).upper()
        except:
            pass

        # Fallback: look for single letter A-Z
        match = re.search(r'\b([A-Z])\b', raw)
        if match:
            return match.group(1).upper()

        return raw.strip().upper()

    def format_result(self,
                      example,
                      response: str,
                      entropy: float,
                      surprisal: float) -> dict:
        """Format result as dict for BBH."""
        return {
            "id": example.id,
            "question": example.question,
            "options": example.options,
            "gold_answer": example.gold_answer_letter,
            "gold_answer_full": example.gold_answer if hasattr(example, 'gold_answer') else None,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
            "benchmark": example.benchmark if hasattr(example, 'benchmark') else "bbh",
        }
