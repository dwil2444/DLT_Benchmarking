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
    def __init__(self, model_name: str, kshot: int = 0, is_large_model: bool = False):
        super().__init__(model_name, kshot)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if is_large_model:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",  # best tradeoff
                bnb_4bit_compute_dtype="float16"
            )

        else:
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quant_config,
            cache_dir = "/bigtemp/czm5kz"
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
    def compute_surprisal(
            self, example,
            max_new_tokens: int = 128,
            num_beams: int = 1
    ) -> float:
        """
        Compute peak surprisal across generated tokens.

        Args:
            example: QA example with fields (instruction, context, question).
            max_new_tokens (int): max new tokens to generate.
            num_beams (int): beam width (1 = greedy decoding).

        Returns:
            float: peak surprisal (bits) across generated tokens.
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

        # Generated token IDs (excluding prompt)
        gen_ids = outputs.sequences[:, input_data["input_ids"].shape[1]:][0]

        step_surprisals = []
        for step_logits, token_id in zip(outputs.scores, gen_ids):
            # Skip EOS/pad
            if token_id in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
                continue

            # Take probability of the chosen token
            probs = F.softmax(step_logits, dim=-1)[0]  # first beam
            token_prob = probs[token_id].item()

            # Surprisal = -log2(p)
            surprisal = -math.log2(token_prob + 1e-12)  # avoid log(0)
            step_surprisals.append(surprisal)

        if not step_surprisals:
            return 0.0

        return max(step_surprisals)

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
                      surprisal: float,) -> dict:
        return {
            "id": example.id,
            "context": example.context,
            "question": example.question,
            "gold_answer": example.gold_answers,
            "entropy": entropy,
            "surprisal": surprisal,
            "model_response": response,
        }

