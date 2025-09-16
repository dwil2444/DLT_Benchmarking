# qa/prompter.py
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


class QuorefPrompter(BasePrompter):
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
                f"Context:\n{example.context}\n\n"
                f"Question:\n{example.question}\n"
            )
        else:
            pb.user(
                example.instruction + "\n\n"
                                      f"Context:\n{example.context}\n\n"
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
        """
        Compute the average token-level entropy for the model's
        output distribution given the QA prompt.

        Args:
            example: QA example with fields (instruction, context, question).

        Returns:
            float: mean entropy (bits) across all generated tokens.
        """
        # Build prompt and tokenize
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        input_ids = input_data["input_ids"]
        attention_mask = input_data["attention_mask"]

        # Forward pass to get logits
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [batch, seq_len, vocab_size]

        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)  # same shape

        # Compute entropy at each position
        # entropies = -torch.sum(probs * torch.log(probs + 1e-12), dim=-1)  # [batch, seq_len]
        entropies = torch.sum(torch.special.entr(probs), dim=-1)

        # Take mean entropy over tokens (exclude padding)
        mask = attention_mask.bool()
        mean_entropy = (entropies * mask).sum() / mask.sum()

        return mean_entropy.item()

    @torch.no_grad()
    def compute_generation_entropy(self, example,
                                   max_new_tokens: int = 128,
                                   num_beams: int = 1) -> float:
        """
        Compute the average token-level entropy over the model's
        generated answer sequence.

        Args:
            example: QA example with fields (instruction, context, question).
            max_new_tokens (int): maximum number of tokens to generate.
            num_beams (int): beam width (1 = greedy decoding).

        Returns:
            float: mean entropy (bits) across generated tokens.
        """
        # Build prompt and tokenize
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        # Generate with output scores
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

        # Entropy at each generation step
        step_entropies = []
        for step_logits in outputs.scores:  # list of [batch, vocab]
            probs = F.softmax(step_logits, dim=-1)
            ent = torch.sum(torch.special.entr(probs), dim=-1)  # [batch]
            step_entropies.append(ent.item())
        #return float(torch.tensor(step_entropies).mean().item())
        # Average entropy across generated tokens
        return float(torch.tensor(step_entropies).max().item())
        

    @torch.no_grad()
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

    @torch.no_grad()
    def run(self, example, max_new_tokens=1024, temperature=None, ) -> str:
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
        """
        Extract answer span from LLM output without assuming valid JSON.
        Looks for the 'answer' field or just grabs text inside quotes/brackets.
        """
        # Try to find "answer": "..."
        match = re.search(r'["\']answer["\']\s*:\s*["\'](.*?)["\']', raw)
        if match:
            answer = match.group(1)
        else:
            # fallback: strip to last quoted segment
            match = re.findall(r'["\'](.*?)["\']', raw)
            if match:
                answer = match[-1]
            else:
                answer = raw.strip()

        # Clean tags like <span>...</span>
        answer = re.sub(r"</?span>", "", answer).strip()
        answer = self.clean_answer(answer)
        return answer

    def clean_answer(self, ans: str) -> str:
        """
        Normalize an extracted answer span by removing angle brackets
        and trimming whitespace.
        """
        # Remove <...> wrappers
        ans = re.sub(r"^<(.+)>$", r"\1", ans.strip())
        # Also remove any nested tags like <span>...</span>
        ans = re.sub(r"</?[^>]+>", "", ans)
        return ans.strip()

    def format_result(self,
                      example, response: str,
                      entropy: float,
                      surprisal: float) -> dict:
        return {
            "id": example.id,
            "context": example.context,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }

