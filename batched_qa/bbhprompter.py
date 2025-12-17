# batched_qa/bbhprompter.py

from qa.promptbuilder import ChatPromptBuilder
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import math
import torch
import torch.special
import torch.nn.functional as F
from typing import Dict, List
from utils.logger import CustomLogger
from utils.misc import GetDevice
from batched_qa.base_prompter import BasePrompter

logger = CustomLogger(__name__).logger


class BBHPrompter(BasePrompter):
    """
    Prompter for Big Bench Hard (BBH) using instruction-tuned models with batching.
    Uses chat templates for instruction-following models.
    Supports GPU-accelerated batch processing.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)

        # ---------------------------
        # TOKENIZER (FIX: left padding)
        # ---------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"   # REQUIRED for decoder-only models

        # ---------------------------
        # MODEL LOAD + QUANTIZATION
        # ---------------------------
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
        self.kshot = kshot
        self.allow_system = not model_name.startswith("google/gemma")

    # ============================================================
    # PROMPT BUILDING (per example)
    # ============================================================
    def build_prompt(self, example):
        """
        Build a chat template prompt for instruction-tuned models.
        
        Structure:
            [system]: <instruction>
            [user]: <question>
                    Options:
                    A. ...
                    B. ...
                    ...
        """
        pb = ChatPromptBuilder(allow_system=self.allow_system)

        if self.allow_system:
            pb.system(example.instruction + "\n")

        opts = "\n".join(f"{k}. {v}" for k, v in example.options.items())

        pb.user(
            f"{example.question}\n\n"
            f"Options:\n{opts}\n"
        )
        return pb.build()

    # ============================================================
    # BATCH TOKENIZATION
    # ============================================================
    def _batch_chat_templates(self, examples: List) -> Dict[str, torch.Tensor]:
        """Apply chat template to batch of examples with left padding."""
        chat_prompts = [self.build_prompt(ex) for ex in examples]

        encoded = self.tokenizer.apply_chat_template(
            chat_prompts,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True       # safe now because padding_side="left"
        ).to(self.model.device)

        return encoded

    # ============================================================
    # BATCH ENTROPY
    # ============================================================
    @torch.no_grad()
    def compute_generation_entropy_batch(self, examples: List) -> List[float]:
        """Compute entropy for batch of examples."""
        data = self._batch_chat_templates(examples)
        logits = self.model(
            input_ids=data["input_ids"],
            attention_mask=data["attention_mask"]
        ).logits

        probs = F.softmax(logits, dim=-1)
        ent = torch.sum(torch.special.entr(probs), dim=-1)

        mask = data["attention_mask"].bool()
        mean_ent = (ent * mask).sum(dim=1) / mask.sum(dim=1)

        return mean_ent.tolist()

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
        """Compute surprisal for batch of examples."""
        data = self._batch_chat_templates(examples)

        outputs = self.model.generate(
            **data,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=[self.tokenizer.eos_token_id],
            num_beams=num_beams,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True
        )

        sequences = outputs.sequences
        batch = sequences.size(0)

        # FIX: prompt length is stable because apply_chat_template pads left
        prompt_length = data["input_ids"].shape[1]

        surprisals = []
        for b in range(batch):
            step_surp = []

            for t, step_logits in enumerate(outputs.scores):
                token_id = sequences[b, prompt_length + t]

                if token_id in [
                    self.tokenizer.eos_token_id,
                    self.tokenizer.pad_token_id
                ]:
                    continue

                prob = F.softmax(step_logits[b], dim=-1)[token_id].item()
                step_surp.append(-math.log2(prob + 1e-12))

            surprisals.append(max(step_surp) if step_surp else 0.0)

        return surprisals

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
        """Generate answers for batch of examples."""
        data = self._batch_chat_templates(examples)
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

    def format_result(self, example, response, entropy, surprisal):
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
