# qasrl/prompter.py
from qa.promptbuilder import ChatPromptBuilder
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import torch
import torch.special
import torch.nn.functional as F
from typing import Dict, List, Union
from utils.logger import CustomLogger
from utils.misc import GetDevice
from qa.base_prompter import BasePrompter

logger = CustomLogger(__name__).logger


class QASRLPrompter(BasePrompter):
    def __init__(self, model_name: str, kshot: int = 0):
        super().__init__(model_name, kshot)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True)
        )
        self.model.eval()
        self.device = GetDevice()
        self.kshot = kshot
        self.allow_system = not model_name.startswith("google/gemma")

    def build_prompt(self, example) -> List[Dict[str, str]]:
        pb = ChatPromptBuilder(allow_system=self.allow_system)
        if self.allow_system:
            pb.system(example.instruction + "\n")
            pb.user(
                f"Sentence:\n{example.sentence}\n\n"
                f"Predicate:\n{example.predicate}\n\n"
                f"Question:\n{example.question}\n"
            )
        else:
            pb.user(
                example.instruction + "\n\n"
                f"Sentence:\n{example.sentence}\n\n"
                f"Predicate:\n{example.predicate}\n\n"
                f"Question:\n{example.question}"
            )
        if self.kshot > 0:
            pass  # TODO: ICL support

        return pb.build()

    def add_demos_to_messages(self, instruction: str,
                              demos: Union[None, List[Dict[str, str]]] = None) -> ChatPromptBuilder:
        if not demos:
            raise ValueError("There are no ICL examples in the demos list")

        builder = ChatPromptBuilder(allow_system=self.allow_system)
        if self.allow_system:
            builder.system(instruction)
        else:
            builder.user(instruction)

        for demo in demos:
            builder.user(demo["input"]).assistant(demo["output"])
        return builder


    @torch.no_grad()
    def compute_entropy(self, example) -> float:
        """Compute the average token-level entropy for the model's output distribution."""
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
        entropies = torch.sum(torch.special.entr(probs), dim=-1)

        mask = attention_mask.bool()
        mean_entropy = (entropies * mask).sum() / mask.sum()
        return mean_entropy.item()


    @torch.no_grad()
    def compute_answer_surprisal(self, example) -> float:
        """
        Compute mean token-level surprisal of the gold answer
        given the context + question prompt.

        Surprisal = - log p(gold_token | prompt + previous gold tokens)
        """
        # 1. Build prompt
        prompt_text = self.build_prompt(example)

        # 2. Tokenize prompt and gold answer separately
        prompt_ids = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        )["input_ids"].to(self.model.device)

        answer_ids = self.tokenizer(
            example.gold_answers[0],  # assume first gold span
            return_tensors="pt",
            add_special_tokens=False
        )["input_ids"].to(self.model.device)

        # 3. Concatenate [prompt + gold_answer]
        input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
        attention_mask = torch.ones_like(input_ids)

        # 4. Forward pass
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [1, seq_len, vocab]

        # 5. Slice logits so we only score gold answer tokens
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]

        # Log probs for all tokens
        log_probs = F.log_softmax(shift_logits, dim=-1)

        # Indices corresponding to gold answer tokens
        answer_start = prompt_ids.shape[1]
        answer_end = input_ids.shape[1]
        answer_labels = shift_labels[:, answer_start:answer_end]

        # Gather log probs for gold answer tokens
        token_log_probs = log_probs[:, answer_start - 1:answer_end - 1, :]
        gold_log_probs = token_log_probs.gather(-1, answer_labels.unsqueeze(-1)).squeeze(-1)

        # Surprisal = - log p
        surprisals = -gold_log_probs
        mean_surprisal = surprisals.mean().item()

        return mean_surprisal


    def compute_surprisal(self, example) -> float:
        """Compute mean token-level surprisal (negative log probability of observed tokens)."""
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)
        input_ids = input_data["input_ids"]  # [1, seq_len]
        attention_mask = input_data["attention_mask"]
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [1, seq_len, vocab_size]
        # Shift so that for each position t, we look at p(x_t | x_<t)
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)  # log p distribution
        # Gather log p of the actual tokens
        token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        # Surprisal = - log p
        surprisals = -token_log_probs
        # Mask out padding
        mask = attention_mask[:, 1:].bool()
        mean_surprisal = (surprisals * mask).sum() / mask.sum()
        return mean_surprisal.detach().item()


    @torch.no_grad()
    def compute_generation_entropy(self, example,
                                   max_new_tokens: int = 128,
                                   num_beams: int = 1) -> float:
        """Compute the average token-level entropy over the model's generated answer sequence."""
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

        step_entropies = []
        for step_logits in outputs.scores:
            probs = F.softmax(step_logits, dim=-1)
            ent = torch.sum(torch.special.entr(probs), dim=-1)
            step_entropies.append(ent.item())

        return float(torch.tensor(step_entropies).mean().item())

    @torch.no_grad()
    def run(self, example, max_new_tokens=128, temperature=None) -> str:
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        input_ids = input_data["input_ids"]
        attention_mask = input_data["attention_mask"]

        gen_outputs = self.model.generate(
            input_ids=input_ids,
            pad_token_id=self.tokenizer.eos_token_id,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            eos_token_id=[self.tokenizer.eos_token_id],
            do_sample=False,
        )
        s = gen_outputs[0][input_ids.shape[-1]:]
        return self.tokenizer.decode(s, skip_special_tokens=True)

    def parse_qa_response(self, raw: str) -> str:
        """Extract answer span from LLM output without assuming valid JSON."""
        match = re.search(r'["\']answer["\']\s*:\s*["\'](.*?)["\']', raw)
        if match:
            answer = match.group(1)
        else:
            match = re.findall(r'["\'](.*?)["\']', raw)
            answer = match[-1] if match else raw.strip()

        answer = re.sub(r"</?span>", "", answer).strip()
        return self.clean_answer(answer)

    def clean_answer(self, ans: str) -> str:
        """Normalize an extracted answer span."""
        ans = re.sub(r"^<(.+)>$", r"\1", ans.strip())
        ans = re.sub(r"</?[^>]+>", "", ans)
        return ans.strip()

    def format_result(self, example, response: str,
                      entropy: float,
                      surprisal: float) -> dict:
        return {
            "id": example.id,
            "sentence": example.sentence,
            "predicate": example.predicate,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }

