# qa/supergpqa_prompter.py
from qa.promptbuilder import ChatPromptBuilder
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import math
import torch
import torch.special
import torch.nn.functional as F
from typing import Dict, List, Union
from utils.logger import CustomLogger
from utils.misc import GetDevice
from qa.base_prompter import BasePrompter


logger = CustomLogger(__name__).logger


class SuperGPQAPrompter(BasePrompter):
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
        self.kshot = kshot
        self.allow_system = not model_name.startswith("google/gemma")

    # ---------------------------
    # PROMPT CONSTRUCTION
    # ---------------------------
    def build_prompt(self, example) -> List[Dict[str, str]]:
        """
        Construct a chat-style prompt:
            System: instruction
            User:   question + options
        """
        pb = ChatPromptBuilder(allow_system=self.allow_system)

        # System prompt
        if self.allow_system:
            pb.system(example.instruction + "\n")
        else:
            # Gemini / Gemma style
            pass

        # Build options block
        opts = "\n".join(f"{k}. {v}" for k, v in example.options.items())

        # User message
        pb.user(
            f"Question:\n{example.question}\n\n"
            f"Options:\n{opts}\n"
        )

        return pb.build()

    # ---------------------------
    # ENTROPY, SURPRISAL, GENERATION
    # (identical to QuorefPrompter)
    # ---------------------------
    @torch.no_grad()
    def compute_generation_entropy(self, example) -> float:
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        input_ids = input_data["input_ids"]
        attention_mask = input_data["attention_mask"]

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)

        # token-level entropies
        entropies = torch.sum(torch.special.entr(probs), dim=-1)  # [batch, seq]
        mask = attention_mask.bool()
        mean_entropy = (entropies * mask).sum() / mask.sum()

        return mean_entropy.item()

    @torch.no_grad()
    def compute_surprisal(self, example,
                          max_new_tokens: int = 128,
                          num_beams: int = 1) -> float:

        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        outputs = self.model.generate(
            **input_data,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=[self.tokenizer.eos_token_id],
            num_beams=num_beams,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True
        )

        gen_ids = outputs.sequences[:, input_data["input_ids"].shape[1]:][0]

        step_surprisals = []
        for step_logits, token_id in zip(outputs.scores, gen_ids):
            if token_id in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                continue

            probs = F.softmax(step_logits, dim=-1)[0]
            token_prob = probs[token_id].item()
            surprisal = -math.log2(token_prob + 1e-12)
            step_surprisals.append(surprisal)

        return max(step_surprisals) if step_surprisals else 0.0

    @torch.no_grad()
    def run(self, example,
            max_new_tokens=1024,
            temperature=None) -> str:

        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        gen_outputs = self.model.generate(
            **input_data,
            max_new_tokens=max_new_tokens,
            eos_token_id=[self.tokenizer.eos_token_id],
            do_sample=False
        )

        s = gen_outputs[0][input_data["input_ids"].shape[-1]:]
        return self.tokenizer.decode(s, skip_special_tokens=True)

    # ---------------------------
    # PARSING MODEL OUTPUT
    # ---------------------------
    def parse_qa_response(self, raw: str) -> str:
        """
        Extracts an option letter from model output.
        Looks for: {"answer": "C"} or isolated letters.
        """
        # Try JSON
        match = re.search(r'["\']answer["\']\s*:\s*["\']([A-Za-z])["\']', raw)
        if match:
            return match.group(1).strip().upper()

        # Try to find standalone A/B/C/D/E/F
        match = re.search(r'([A-Fa-f])', raw)
        if match:
            return match.group(1).upper()

        # Fallback
        return raw.strip().upper()

    # ---------------------------
    # FORMAT RESULT
    # ---------------------------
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

            # model outputs
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,

            # metadata from SuperGPQA
            "discipline": example.discipline,
            "field": example.field,
            "subfield": example.subfield,
            "difficulty": example.difficulty,
            "is_calculation": example.is_calculation,
        }

