# qa/run_prompting.py
import json
from tqdm import tqdm
import fire
from data.QAentry import QAEntry
from qa import get_prompter
from utils.logger import CustomLogger

logger = CustomLogger(__name__).logger


def answer_questions(input_json: str,
                          output_json: str,
                          max_new_tokens: int = 1024,
                          temperature: float = None,
                          model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
                          is_large_model: bool = False,
                          **kwargs):

    with open(input_json, 'r') as f:
        questions = json.load(f)
    prompter = get_prompter(input_json=input_json,
                            model_name=model_name, is_large_model=is_large_model)
    results = []
    logger.info("="*100)
    for item in tqdm(questions):
        example = QAEntry(item)
        logger.info(f"Q-ID: {example.id}")
        logger.info(f"Question: {example.question}")
        try:
            response = prompter.run(example,
                                    max_new_tokens,
                                    temperature,)
            print("ORIGINAL RESPONSE:", response)
            #entropy = prompter.compute_generation_entropy(example=example)
            surprisal = prompter.compute_surprisal(example=example)
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            response = "[GENERATION ERROR]"
            exit()
        response = prompter.parse_qa_response(response)
        result = prompter.format_result(example=example,
                                        response=response,
                                        #entropy=entropy,
                                        surprisal=surprisal,)
        logger.info(f"Response: {response}")
        logger.info("="*100)
        results.append(result)

        if questions.index(item) == 10:
            break

    with open(output_json, "w") as fout:
        json.dump(results, fout, indent=2, ensure_ascii=False)

    logger.info(f"[✓] Saved {len(results)} responses to {output_json}")


if __name__ == "__main__":
    fire.Fire(answer_questions)
