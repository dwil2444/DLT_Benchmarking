import spacy
import benepar
from nltk import Tree

# Load spaCy
nlp = spacy.load("en_core_web_sm")

# Attach benepar parser safely
if "benepar" not in nlp.pipe_names:
    try:
        nlp.add_pipe("benepar", config={"model": "benepar_en3_roberta"})
    except ValueError:
        benepar.download("benepar_en3")
        nlp.add_pipe("benepar", config={"model": "benepar_en3_roberta"})


def _compute_yngve_depth_for_tree(tree: Tree, current_depth=0):
    """
    Recursively compute Yngve depths for all terminal words in a tree.
    """
    if isinstance(tree, str):  # terminal word
        return [current_depth]

    depths = []
    n_children = len(tree)

    for i, child in enumerate(tree):
        # children to the right = load to keep in memory
        right_load = n_children - i - 1
        depths.extend(_compute_yngve_depth_for_tree(child, current_depth + right_load))

    return depths


def compute_yngve_depth(text: str, mode: str = "mean") -> float:
    """
    Compute the Yngve depth index of a sentence.

    Args:
        text (str): Input sentence.
        mode (str): "mean" for average Yngve depth per word, "max" for maximum depth.

    Returns:
        float: Yngve depth score (0 if empty/unparsable).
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
            word_depths = _compute_yngve_depth_for_tree(tree)
            if word_depths:
                if mode == "mean":
                    depths.append(sum(word_depths) / len(word_depths))
                elif mode == "max":
                    depths.append(max(word_depths))
        except Exception:
            continue  # skip if parsing fails

    return sum(depths) / len(depths) if depths else 0.0
