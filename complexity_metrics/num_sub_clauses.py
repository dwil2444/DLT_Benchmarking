from complexity_metrics import get_nlp
from utils.logger import CustomLogger
logger = CustomLogger(__name__)


def count_subordinate_clauses(text: str, lang: str = "en") -> int:
    """
    Count the number of subordinate clauses in a sentence using dependency labels.

    Args:
        text (str): Input sentence.
        lang (str): Language code for spaCy parser ("en", "fr", "de", "it").
                    Defaults to "en".

    Returns:
        int: Number of subordinate clauses detected.
    """
    return subordinate_clauses_from_doc(get_nlp(lang)(text))


def subordinate_clauses_from_doc(doc) -> int:
    count = 0

    # Dependency labels commonly associated with subordinate clauses
    subordinate_labels = {"advcl", "ccomp", "xcomp", "acl", "relcl"}

    for token in doc:
        if token.dep_ in subordinate_labels:
            count += 1

    return count


# Example usage
if __name__ == "__main__":
    examples = [
        "The book that I borrowed from the library is interesting.",
        "She left because she was tired.",
        "I think that he knows the answer.",
    ]
    for s in examples:
        logger.info(f"{s}\nSubordinate clauses: {count_subordinate_clauses(s)}\n")
