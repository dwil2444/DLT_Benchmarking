"""Count question tokens with the pinned instruction-model tokenizers."""

from functools import lru_cache


MODELS = {
    "meta-llama": ("LLaMA-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
    "mistralai": ("Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.3"),
    "allenai": ("OLMo-3-7B", "allenai/OLMo-3-7B-Instruct"),
    "Qwen": ("Qwen-2.5-7B", "Qwen/Qwen2.5-7B-Instruct"),
}
MODEL_KEYS = {name: key for key, (name, _) in MODELS.items()}


@lru_cache(maxsize=len(MODELS))
def load_tokenizer(repo_id: str, revision: str):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    from tokenizers import Tokenizer

    try:
        path = hf_hub_download(repo_id, "tokenizer.json", revision=revision)
    except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
        raise ValueError(
            f"Could not load {repo_id}'s tokenizer at {revision}. "
            "Make its tokenizer.json available in the Hugging Face cache or sign in with access to the model."
        ) from exc
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def question_token_lengths(questions, model: str, revisions: dict) -> list:
    _, repo = MODELS[model]
    tokenizer = load_tokenizer(repo, revisions[repo])
    texts = list(questions)
    lengths = []
    for start in range(0, len(texts), 512):
        batch = tokenizer.encode_batch_fast(texts[start:start + 512], add_special_tokens=False)
        lengths.extend(len(encoding.ids) for encoding in batch)
    return lengths
