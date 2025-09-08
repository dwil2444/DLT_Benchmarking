import spacy
import benepar
from nltk import Tree
from utils.logger import CustomLogger
logger = CustomLogger(__name__)


# Load spaCy
nlp = spacy.load("en_core_web_sm")

# Attach benepar parser safely
if "benepar" not in nlp.pipe_names:
    try:
        nlp.add_pipe("benepar", config={"model": "benepar_en3_roberta"})
    except ValueError:
        benepar.download("benepar_en3")
        nlp.add_pipe("benepar", config={"model": "benepar_en3_roberta"})


def _compute_frazier_depth_for_tree(tree: Tree, current_depth=0):
    """
    Recursively compute Frazier depths for all terminal words in a tree.
    """
    if isinstance(tree, str):  # terminal word
        return [current_depth]

    depths = []
    n_children = len(tree)

    for i, child in enumerate(tree):
        # Right-branching: increase depth for all children except the leftmost
        extra_depth = 1 if i > 0 else 0
        depths.extend(_compute_frazier_depth_for_tree(child, current_depth + extra_depth))

    return depths


def compute_frazier_depth(text: str, mode: str = "mean") -> float:
    """
    Compute the Frazier depth index of a sentence.

    Args:
        text (str): Input sentence.
        mode (str): "mean" for average Frazier depth per word, "max" for maximum depth.

    Returns:
        float: Frazier depth score (0 if empty/unparsable).
    """
    if not text or text.strip() == "":
        return 0.0

    doc = nlp(text)
    if not doc.sents or all(tok.is_punct for tok in doc):
        return 0.0

    depths = []
    for sent in doc.sents:
        try:
            tree_str = sent._.parse_string
            tree = Tree.fromstring(tree_str)
            word_depths = _compute_frazier_depth_for_tree(tree)
            if word_depths:
                if mode == "mean":
                    depths.append(sum(word_depths) / len(word_depths))
                elif mode == "max":
                    depths.append(max(word_depths))
        except Exception:
            continue  # skip if parsing fails

    return sum(depths) / len(depths) if depths else 0.0
