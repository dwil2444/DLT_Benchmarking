# qa/run_prompting_base.py
import json
from tqdm import tqdm
import fire

from data.QAentry import QAEntry
from utils.logger import CustomLogger

# Import your new base prompter
from base_qa import  get_prompter


logger = CustomLogger(__name__).logger


def answer_questions_base(
        input_json: str,
        output_json: str,
        max_new_tokens: int = 1024,
        temperature: float = None,
        model_name: str = "meta-llama/Meta-Llama-3-8B",   # default BASE model
        is_large_model: bool = False,
        **kwargs,
):
    """
    Run QA prompting for *base* (non-instruct) models.
    Uses plain-text prompting with QuorefBasePrompter.
    """

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------
    with open(input_json, "r") as f:
        questions = json.load(f)

    # Initialize base-model prompter
    prompter = get_prompter(input_json=input_json,
                            model_name=model_name, is_large_model=is_large_model)

    results = []
    logger.info("=" * 100)
    logger.info(f"Loaded {len(questions)} questions")
    logger.info(f"Using BASE model: {model_name}")

    # -----------------------------------------------------
    # Loop over examples
    # -----------------------------------------------------
    for item in tqdm(questions):
        example = QAEntry(item)

        logger.info(f"Q-ID: {example.id}")
        logger.info(f"Question: {example.question}")

        try:
            # 1. Model output
            response = prompter.run(
                example,
                max_new_tokens=max_new_tokens,
                temperature=temperature
            )

            # 2. Entropy and surprisal
            entropy = prompter.compute_generation_entropy(example=example)
            surprisal = prompter.compute_surprisal(example=example)

        except Exception as e:
            logger.error(f"[ERROR] Generation failed: {e}")
            response = "[GENERATION ERROR]"
            entropy = None
            surprisal = None

        # 3. Clean answer
        parsed = prompter.parse_qa_response(response)

        # 4. Format final output
        result = prompter.format_result(
            example=example,
            response=parsed,
            entropy=entropy,
            surprisal=surprisal
        )
        results.append(result)

        logger.info(f"Response: {parsed}")
        logger.info("=" * 100)

    # -----------------------------------------------------
    # Save output
    # -----------------------------------------------------
    with open(output_json, "w") as fout:
        json.dump(results, fout, indent=2, ensure_ascii=False)

    logger.info(f"[✓] Saved {len(results)} responses to {output_json}")


if __name__ == "__main__":
    fire.Fire(answer_questions_base)
