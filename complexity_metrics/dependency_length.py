from complexity_metrics import get_nlp
from utils.logger import CustomLogger
logger = CustomLogger(__name__)


def compute_mean_dependency_length(text: str, lang: str = "en") -> float:
    """
    Compute the mean dependency length (MDL) of a sentence.
    
    Args:
        text (str): Input sentence.
        lang (str): Language code for spaCy parser ("en", "fr", "de", "it").
                    Defaults to "en".
    
    Returns:
        float: Mean dependency length. 0.0 if no dependencies.
    """
    return mean_dependency_length_from_doc(get_nlp(lang)(text))


def mean_dependency_length_from_doc(doc) -> float:
    dep_lengths = []

    for sent in doc.sents:
        for token in sent:
            if token.head == token:  # skip root
                continue
            dep_lengths.append(abs(token.i - token.head.i))

    return sum(dep_lengths) / len(dep_lengths) if dep_lengths else 0.0
