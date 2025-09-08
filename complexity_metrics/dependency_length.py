import spacy
from utils.logger import CustomLogger
logger = CustomLogger(__name__)


nlp = spacy.load("en_core_web_sm")


def compute_mean_dependency_length(text: str) -> float:
    """
    Compute the mean dependency length (MDL) of a sentence.
    
    Args:
        text (str): Input sentence.
    
    Returns:
        float: Mean dependency length. 0.0 if no dependencies.
    """
    doc = nlp(text)
    dep_lengths = []

    for sent in doc.sents:
        for token in sent:
            if token.head == token:  # skip root
                continue
            dep_lengths.append(abs(token.i - token.head.i))

    return sum(dep_lengths) / len(dep_lengths) if dep_lengths else 0.0
