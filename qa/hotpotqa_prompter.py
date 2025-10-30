# qa/prompter_hotpotqa.py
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


class HotPotQAPrompter(BasePrompter):
    """
    Prompter class for the HotpotQA dataset.
    Prompts the model to perform multi-hop reasoning over context paragraphs
    and return an extractive answer span.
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
        self.kshot = kshot
        self.allow_system = not model_name.startswith("google/gemma")

    # ---------------------------------------------------------------------
    # Prompt construction
    # ---------------------------------------------------------------------
    def build_prompt(self, example) -> List[Dict[str, str]]:
        """
        Construct the chat prompt for a HotpotQA example.
        """
        pb = ChatPromptBuilder(allow_system=self.allow_system)

        instruction = example.instruction or (
            "Answer the question based on the given context. "
            "Return the answer as a short span from the context in JSON format: "
            '{ \"answer\": \"<span>\" }.'
        )

        if self.allow_system:
            pb.system(instruction + "\n")
            pb.user(f"Context:\n{example.context}\n\nQuestion:\n{example.question}\n")
        else:
            pb.user(
                instruction + "\n\n"
                f"Context:\n{example.context}\n\n"
                f"Question:\n{example.question}"
            )

        if self.kshot > 0:
            pass  # (optional few-shot extension)

        return pb.build()

    # ---------------------------------------------------------------------
    # Entropy & Surprisal computation
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def compute_generation_entropy(
        self,
        example,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        use_peak: bool = True,
    ) -> float:
        """
        Compute entropy across generated tokens; peak or mean depending on use_peak.
        """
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
            output_scores=True,
        )

        gen_ids = outputs.sequences[:, input_data["input_ids"].shape[1]:][0]
        step_entropies = []

        for step_logits, token_id in zip(outputs.scores, gen_ids):
            if token_id in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                continue
            probs = F.softmax(step_logits, dim=-1)
            ent = torch.sum(torch.special.entr(probs), dim=-1) / math.log(2)
            step_entropies.append(ent.item())

        if not step_entropies:
            return 0.0

        return max(step_entropies) if use_peak else sum(step_entropies) / len(step_entropies)

    @torch.no_grad()
    def compute_surprisal(
        self, example, max_new_tokens: int = 256, num_beams: int = 1
    ) -> float:
        """
        Compute peak surprisal (−log2 p(token)) across generated tokens.
        """
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        outputs = self.model.generate(
            **input_data,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=[self.tokenizer.eos_token_id],
            num_beams=num_beams,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

        gen_ids = outputs.sequences[:, input_data["input_ids"].shape[1]:][0]
        step_surprisals = []

        for step_logits, token_id in zip(outputs.scores, gen_ids):
            if token_id in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                continue
            probs = F.softmax(step_logits, dim=-1)[0]
            token_prob = probs[token_id].item()
            step_surprisals.append(-math.log2(token_prob + 1e-12))

        return max(step_surprisals) if step_surprisals else 0.0

    # ---------------------------------------------------------------------
    # Inference & parsing
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def run(self, example, max_new_tokens=256, temperature=None) -> str:
        """
        Generate the model's answer to a given HotpotQA example.
        """
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        outputs = self.model.generate(
            **input_data,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=[self.tokenizer.eos_token_id],
            do_sample=False,
        )

        generated_ids = outputs[0][input_data["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def parse_qa_response(self, raw: str) -> str:
        """Extract answer span from raw model text."""
        match = re.search(r'["\']answer["\']\s*:\s*["\'](.*?)["\']', raw)
        if match:
            answer = match.group(1)
        else:
            quotes = re.findall(r'["\'](.*?)["\']', raw)
            answer = quotes[-1] if quotes else raw.strip()
        answer = re.sub(r"</?span>", "", answer).strip()
        return self.clean_answer(answer)

    def clean_answer(self, ans: str) -> str:
        """Remove angle brackets or leftover HTML."""
        ans = re.sub(r"^<(.+)>$", r"\1", ans.strip())
        ans = re.sub(r"</?[^>]+>", "", ans)
        return ans.strip()

    def format_result(self, example, response: str, entropy: float, surprisal: float) -> dict:
        """Return a structured record for saving."""
        return {
            "id": example.id,
            "context": example.context,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }
