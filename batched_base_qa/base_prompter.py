# batched_base_qa/base_prompter.py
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


class BatchedBaseQAPrompter(BasePrompter):
    """
    Prompter for *base* (pre-alignment) LMs with batching support.
    Uses plain-text prompts without system/user roles or chat templates.
    Overrides batch methods for GPU-accelerated processing.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"   # REQUIRED for decoder-only models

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
            quantization_config=quant_config,
            cache_dir = "/bigtemp/czm5kz",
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
    #       GENERATION (single)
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
    #       ENTROPY (single)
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

    # ---------------------------
    #       SURPRISAL (single)
    # ---------------------------
    @torch.no_grad()
    def compute_surprisal(
        self, example, max_new_tokens: int = 128, num_beams: int = 1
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

    # ============================================================
    # BATCH TOKENIZATION
    # ============================================================
    def _batch_tokenize(self, examples: List) -> Dict[str, torch.Tensor]:
        """Tokenize batch of examples with left padding."""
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
        max_new_tokens: int = 128,
        temperature: float = None
    ) -> List[str]:
        """Batch generation for base models."""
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
    def compute_generation_entropy_batch(
        self,
        examples: List,
        max_new_tokens: int = 128,
        num_beams: int = 1,
        use_peak: bool = True
    ) -> List[float]:
        """Batch entropy computation for base models."""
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
        entropies_list = []

        for b in range(batch_size):
            gen_ids = sequences[b, prompt_length:]
            entropies = []

            for step_logits, tok_id in zip(outputs.scores, gen_ids):
                if tok_id == self.tokenizer.eos_token_id:
                    continue

                probs = F.softmax(step_logits[b], dim=-1)
                ent = torch.sum(torch.special.entr(probs), dim=-1) / math.log(2)
                entropies.append(ent.item())

            if not entropies:
                entropies_list.append(0.0)
            else:
                entropies_list.append(max(entropies) if use_peak else sum(entropies) / len(entropies))

        return entropies_list

    # ============================================================
    # BATCH SURPRISAL
    # ============================================================
    @torch.no_grad()
    def compute_surprisal_batch(
        self,
        examples: List,
        max_new_tokens: int = 128,
        num_beams: int = 1
    ) -> List[float]:
        """Batch surprisal computation for base models."""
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

    # ---------------------------
    #   PARSING & RESULT FORMAT
    # ---------------------------
    def parse_qa_response(self, raw: str) -> str:
        """Parse response to extract answer letter."""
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

    def format_result(self, example, response, entropy, surprisal):
        """Format result as dict."""
        return {
            "id": example.uuid if hasattr(example, 'uuid') else example.id,
            "question": example.question,
            "options": example.options if hasattr(example, 'options') else {},
            "gold_answer": example.gold_answer_letter if hasattr(example, 'gold_answer_letter') else None,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
            "discipline": example.discipline if hasattr(example, 'discipline') else None,
            "field": example.field if hasattr(example, 'field') else None,
            "subfield": example.subfield if hasattr(example, 'subfield') else None,
            "difficulty": example.difficulty if hasattr(example, 'difficulty') else None,
            "is_calculation": example.is_calculation if hasattr(example, 'is_calculation') else None,
        }
