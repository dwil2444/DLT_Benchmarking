# batched_qa/mmlu_prompter.py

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


class MMLUPrompter(BasePrompter):
    """
    Prompter for MMLU using instruct/aligned models with chat-style prompts.
    Mirrors the structure of other instruct batched prompters.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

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
        self.allow_system = True

    # PROMPT BUILDING
    def build_prompt(self, example):
        pb = ChatPromptBuilder(allow_system=self.allow_system)

        if self.allow_system and hasattr(example, "instruction"):
            pb.system(example.instruction + "\n")

        opts = "\n".join(f"{k}. {v}" for k, v in (getattr(example, "options", {}) or {}).items())

        pb.user(
            f"Question:\n{example.question}\n\n"
            f"Options:\n{opts}\n"
        )

        return pb.build()

    def _batch_chat_templates(self, examples: List) -> Dict[str, torch.Tensor]:
        chat_prompts = [self.build_prompt(ex) for ex in examples]

        encoded = self.tokenizer.apply_chat_template(
            chat_prompts,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True
        ).to(self.model.device)

        return encoded

    @torch.no_grad()
    def run_batch(self, examples: List, max_new_tokens: int = 1024, temperature: float = None) -> List[str]:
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

    def parse_qa_response(self, raw: str) -> str:
        match = re.search(r'["\']answer["\']\s*:\s*["\']([A-Za-z])["\']', raw)
        if match:
            return match.group(1).strip().upper()

        match = re.search(r'\b([A-F])\b', raw)
        if match:
            return match.group(1).upper()

        return raw.strip().upper()

    def format_result(self, example, response, entropy, surprisal):
        return {
            "id": getattr(example, "uuid", None) or getattr(example, "id", None),
            "question": example.question,
            "options": getattr(example, "options", {}),
            "gold_answer": getattr(example, "gold_answer_letter", None) or getattr(example, "gold_answer", None),
            "subject": getattr(example, "subject", None),
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }
