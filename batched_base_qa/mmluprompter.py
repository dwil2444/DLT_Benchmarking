# batched_base_qa/mmluprompter.py

import re
import math
import torch
import torch.nn.functional as F
import torch.special
from typing import List, Dict

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from utils.logger import CustomLogger
from utils.misc import GetDevice

from batched_base_qa.base_prompter import BatchedBaseQAPrompter


logger = CustomLogger(__name__).logger


class MMLUBatchedPrompter(BatchedBaseQAPrompter):
    """
    Prompter for MMLU using *base* (pre-alignment) models.
    Plain-text prompting, no system/user chat roles.
    Mirrors SuperGPQABatchedPrompter for consistency.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot, is_large_model)

    # ----------------------------------------------------
    # PROMPT BUILDING (PLAIN TEXT)
    # ----------------------------------------------------
    def build_prompt(self, example) -> str:
        """
        Expected structure:

            Question:
            <question>

            Options:
            A. ...
            B. ...
            C. ...

            Answer:
        """
        opts = "\n".join(f"{k}. {v}" for k, v in example.options.items())

        prompt = (
            f"Answer the following multiple-choice question.\n\n"
            f"Question:\n{example.question}\n\n"
            f"Options:\n{opts}\n\n"
            f"Answer:"
        )

        return prompt

    # ----------------------------------------------------
    # BATCH TOKENIZATION (PLAIN TEXT)
    # ----------------------------------------------------
    def _batch_tokenize(self, examples: List) -> Dict[str, torch.Tensor]:
        prompts = [self.build_prompt(ex) for ex in examples]

        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        ).to(self.model.device)

        return encoded

    # ----------------------------------------------------
    # BATCH GENERATION
    # ----------------------------------------------------
    @torch.no_grad()
    def run_batch(
        self,
        examples: List,
        max_new_tokens: int = 1024,
        temperature: float = None
    ) -> List[str]:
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
        outputs = []

        for b in range(sequences.size(0)):
            gen_ids = sequences[b][prompt_length:]
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            outputs.append(decoded)

        return outputs

    # ----------------------------------------------------
    # BATCH ENTROPY (GENERATION ENTROPY)
    # ----------------------------------------------------
    @torch.no_grad()
    def compute_generation_entropy_batch(self, examples: List) -> List[float]:
        data = self._batch_tokenize(examples)

        outputs = self.model.generate(
            **data,
            max_new_tokens=128,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.eos_token_id,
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

            entropies_list.append(max(entropies) if entropies else 0.0)

        return entropies_list

    # ----------------------------------------------------
    # BATCH SURPRISAL (GENERATION SURPRISAL)
    # ----------------------------------------------------
    @torch.no_grad()
    def compute_surprisal_batch(
        self,
        examples: List,
        max_new_tokens: int = 128,
        num_beams: int = 1,
    ) -> List[float]:

        data = self._batch_tokenize(examples)

        outputs = self.model.generate(
            **data,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        sequences = outputs.sequences
        batch_size = sequences.size(0)
        prompt_length = data["input_ids"].shape[1]

        surprisal_list = []

        for b in range(batch_size):
            gen_ids = sequences[b, prompt_length:]
            surprisals = []

            for step_logits, tok_id in zip(outputs.scores, gen_ids):
                if tok_id == self.tokenizer.eos_token_id:
                    continue

                probs = F.softmax(step_logits[b], dim=-1)
                p = probs[tok_id].item()
                surprisals.append(-math.log2(p + 1e-12))

            surprisal_list.append(max(surprisals) if surprisals else 0.0)

        return surprisal_list

    # ----------------------------------------------------
    # PARSE RESPONSE
    # ----------------------------------------------------
    def parse_qa_response(self, raw: str) -> str:
        raw = raw.strip()

        # JSON-style
        m = re.search(r'["\']answer["\']\s*:\s*["\']([A-Za-z])["\']', raw)
        if m:
            return m.group(1).upper()

        # A–F fallback
        m = re.search(r'\b([A-Fa-f])\b', raw)
        if m:
            return m.group(1).upper()

        return raw.upper()

    # ----------------------------------------------------
    # FORMAT FINAL RESULT
    # ----------------------------------------------------
    def format_result(self, example, response: str, entropy: float, surprisal: float) -> dict:
        return {
            "id": getattr(example, "id", None),
            "question": example.question,
            "options": example.options,
            "gold_answer": example.gold_answer_letter,
            "subject": getattr(example, "subject", None),
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }
