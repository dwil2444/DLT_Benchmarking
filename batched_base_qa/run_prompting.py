# batched_base_qa/run_prompting.py
import json
from tqdm import tqdm
import fire
from data.QAentry import QAEntry
from batched_base_qa import get_prompter
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]


def answer_questions(input_json: str,
                     output_json: str,
                     max_new_tokens: int = 1024,
                     temperature: float = None,
                     model_name: str = "meta-llama/Meta-Llama-3-8B",
                     is_large_model: bool = False,
                     batch_size: int = 32,
                     **kwargs):

    # -----------------------
    # Load data
    # -----------------------
    with open(input_json, 'r') as f:
        questions = json.load(f)

    prompter = get_prompter(
        input_json=input_json,
        model_name=model_name,
        is_large_model=is_large_model
    )

    results = []

    logger.info("=" * 100)
    logger.info(f"Loaded {len(questions)} QA items")
    logger.info(f"Batch size = {batch_size}")
    logger.info("=" * 100)

    # -----------------------
    # Batch processing
    # -----------------------
    for batch in tqdm(list(chunks(questions, batch_size))):

        examples = [QAEntry(item) for item in batch]

        # -----------------------
        # Batched model calls
        # -----------------------
        try:
            responses = prompter.run_batch(
                examples,
                max_new_tokens=max_new_tokens,
                temperature=temperature
            )

            entropies = prompter.compute_generation_entropy_batch(examples)
            surprisals = prompter.compute_surprisal_batch(examples)

        except Exception as e:
            logger.error(f"[Batch generation failed] {e}")
            exit()

        # -----------------------
        # Correct logging order:
        # Q-ID → Question → Response for EACH example
        # -----------------------
        for ex, raw_resp, ent, sup in zip(examples, responses, entropies, surprisals):

            clean_resp = prompter.parse_qa_response(raw_resp)

            logger.info(f"Q-ID: {ex.id}")
            logger.info(f"Question: {ex.question}")
            logger.info(f"Response: {clean_resp}")
            logger.info("-" * 80)

            result = prompter.format_result(
                example=ex,
                response=clean_resp,
                entropy=ent,
                surprisal=sup,
            )
            results.append(result)

        logger.info("=" * 100)

    # -----------------------
    # Save results
    # -----------------------
    with open(output_json, "w") as fout:
        json.dump(results, fout, indent=2, ensure_ascii=False)

    logger.info(f"[✓] Saved {len(results)} responses to {output_json}")


if __name__ == "__main__":
    fire.Fire(answer_questions)
