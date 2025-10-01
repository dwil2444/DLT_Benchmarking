# qa/prompter.py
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
    def compute_generation_entropy(
            self, example,
            max_new_tokens: int = 128,
            num_beams: int = 1,
            use_peak: bool = True
    ) -> float:
        """
        Compute entropy over the model's generated tokens.

        Args:
            example: QA example with fields (instruction, context, question).
            max_new_tokens (int): max new tokens to generate.
            num_beams (int): beam width (1 = greedy decoding).
            use_peak (bool): if True, return peak entropy; else return mean.

        Returns:
            float: peak or mean entropy (bits) across generated tokens.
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

        # Get generated token IDs (excluding prompt)
        gen_ids = outputs.sequences[:, input_data["input_ids"].shape[1]:][0]

        step_entropies = []
        for step_logits, token_id in zip(outputs.scores, gen_ids):
            # Skip if EOS or pad
            if token_id in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                continue
            # print probs values
            probs = F.softmax(step_logits, dim=-1)
            ent = torch.sum(torch.special.entr(probs), dim=-1) / math.log(2)  # [batch]
            step_entropies.append(ent.item())

        if not step_entropies:
            return 0.0

        if use_peak:
            return max(step_entropies)
        else:
            return sum(step_entropies) / len(step_entropies)

    @torch.no_grad()
    def compute_perplexity(
            self,
            example,
            max_new_tokens: int = 128,
            num_beams: int = 1,
    ) -> float:
        """
        Compute perplexity of the model's generated response.

        Perplexity is defined as the exponentiated average negative
        log-likelihood (NLL) of the generated tokens:

            PPL = exp( -1/T * sum_t log p(x_t | x_<t) )

        Args:
            example: QA example with fields (instruction, context, question).
            max_new_tokens (int): maximum number of tokens to generate.
            num_beams (int): beam width (1 = greedy decoding).

        Returns:
            float: perplexity of the generated sequence (ignores EOS/pad tokens).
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

        # Get generated token IDs (excluding prompt)
        gen_ids = outputs.sequences[:, input_data["input_ids"].shape[1]:][0]

        log_probs = []
        for step_logits, token_id in zip(outputs.scores, gen_ids):
            # Skip EOS or pad
            if token_id in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                continue
            probs = F.log_softmax(step_logits, dim=-1)  # [batch, vocab]
            log_probs.append(probs[0, token_id].item())

        if not log_probs:
            return float("inf")  # undefined perplexity if no valid tokens

        nll = -sum(log_probs) / len(log_probs)
        perplexity = float(torch.exp(torch.tensor(nll)))
        return perplexity


    @torch.no_grad()
    def compute_pseudo_perplexity(self, example) -> float:
        """
        Compute pseudo-perplexity of the prompt (context + question).
        For each token t in the input, compute -log p(w_t | w_<t),
        average across tokens, and exponentiate.

        Args:
            example: QA example with fields (instruction, context, question).

        Returns:
            float: pseudo-perplexity of the prompt (lower = more familiar).
        """
        # Build prompt and tokenize
        prompt_text = self.build_prompt(example)
        input_data = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=False,  # we only care about the input text
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        input_ids = input_data["input_ids"][0]  # shape: [seq_len]
        attention_mask = input_data["attention_mask"][0]

        # Forward pass to get logits for all positions
        outputs = self.model(input_ids=input_ids.unsqueeze(0),
                             attention_mask=attention_mask.unsqueeze(0))
        logits = outputs.logits.squeeze(0)  # [seq_len, vocab]

        # Compute log-prob of the *true* token at each position
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs[range(len(input_ids)), input_ids]

        # Ignore the first token (no context to predict it) and any padding
        valid_mask = attention_mask.bool()
        valid_mask[0] = False  # skip first token

        valid_token_log_probs = token_log_probs[valid_mask]

        if valid_token_log_probs.numel() == 0:
            return float("inf")

        # Negative log-likelihood per token
        nll = -valid_token_log_probs.mean().item()

        # Exponentiate to get pseudo-perplexity
        return float(torch.exp(torch.tensor(nll)))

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
                      example,
                      response: str,
                      entropy: float,
                      perplexity: float,
                      pseudo_perplexity: float) -> dict:
        return {
            "id": example.id,
            "context": example.context,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "perplexity": perplexity,
            "pseudo_perplexity": pseudo_perplexity,
            "model_response": response,
        }

