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
    Prompter for MMLU using chat-style instruct prompts.
    Mirrors SuperGPQAPrompter structure for consistency in evaluation.
    """

    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)

        # ---------------------------
        # TOKENIZER (left padding)
        # ---------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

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

        # Some models (Gemma) do not allow system messages
        self.allow_system = not model_name.startswith("google/gemma")

    # ============================================================
    # PROMPT BUILDING
    # ============================================================
    def build_prompt(self, example):
        pb = ChatPromptBuilder(allow_system=self.allow_system)

        # MMLU preprocessing does NOT include an instruction in the example.
        # We inject the correct instruction here.
        instruction = (
            "Answer the following multiple-choice question. "
            "Return the answer in JSON format: { \"answer\": \"<option_letter>\" }."
        )

        if self.allow_system:
            pb.system(instruction + "\n")

        # Options come preprocessed as example.options = {A:..., B:...}
        opts = "\n".join(f"{k}. {v}" for k, v in example.options.items())

        pb.user(
            f"Question:\n{example.question}\n\n"
            f"Options:\n{opts}\n"
        )

        return pb.build()

    # ============================================================
    # BATCH TOKENIZATION
    # ============================================================
    def _batch_chat_templates(self, examples: List) -> Dict[str, torch.Tensor]:
        chat_prompts = [self.build_prompt(ex) for ex in examples]

        encoded = self.tokenizer.apply_chat_template(
            chat_prompts,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True      # safe because padding_side="left"
        ).to(self.model.device)

        return encoded

    # ============================================================
    # BATCH ENTROPY (prompt-only)
    # ============================================================
    @torch.no_grad()
    def compute_generation_entropy_batch(self, examples: List) -> List[float]:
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
        max_new_tokens: int = 128,
        num_beams: int = 1
    ) -> List[float]:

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

        # Stable because left padding ensures identical prompt lengths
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
        max_new_tokens: int = 1024,
        temperature: float = None
    ) -> List[str]:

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
    # PARSE RAW MODEL OUTPUT
    # ============================================================
    def parse_qa_response(self, raw: str) -> str:
        # JSON format first
        match = re.search(r'["\']answer["\']\s*:\s*["\']([A-Za-z])["\']', raw)
        if match:
            return match.group(1).strip().upper()

        # fallback A–F
        match = re.search(r'\b([A-F])\b', raw)
        if match:
            return match.group(1).upper()

        return raw.strip().upper()

    # ============================================================
    # FORMAT FINAL OUTPUT RECORD
    # ============================================================
    def format_result(self, example, response, entropy, surprisal):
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
