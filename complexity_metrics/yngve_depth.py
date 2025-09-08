import spacy
import benepar
from nltk import Tree
from utils.logger import CustomLogger

# Initialize logger
logger = CustomLogger(__name__)

# One-time download (run once if not already installed)
# benepar.download("benepar_en3")

# Load spaCy with benepar constituency parser
nlp = spacy.load("en_core_web_sm")
if "benepar" not in nlp.pipe_names:
    nlp.add_pipe("benepar", config={"model": "benepar_en3"})


def _compute_yngve_depth_for_tree(tree: Tree, current_depth=0):
    """
    Recursively compute Yngve depths for all terminal words in a constituency tree.
    """
    try:
        if isinstance(tree, str):  # terminal word
            return [current_depth]

        depths = []
        n_children = len(tree)

        for i, child in enumerate(tree):
            # right siblings = unfinished nodes = extra load
            right_load = n_children - i - 1
            depths.extend(_compute_yngve_depth_for_tree(child, current_depth + right_load))

        return depths
    except Exception as e:
        return [current_depth]


def compute_yngve_depth(text: str,
                        mode: str = "mean") -> float:
    """
    Compute Yngve depth of a sentence using a constituency parse.

    Args:
        text (str): Input sentence.
        mode (str): "mean" for average Yngve depth per word, "max" for maximum depth.

    Returns:
        float: Yngve depth score (0 if unparsable).
    """
    try:
        if not text or text.strip() == "":
            return 0.0

        doc = nlp(text)
        depths = []
    except Exception as e:
        logger.error(e)

    for sent in doc.sents:
        try:
            parse_tree = sent._.parse_string  # benepar adds this extension
            tree = Tree.fromstring(parse_tree)
            word_depths = _compute_yngve_depth_for_tree(tree)
            if word_depths:
                if mode == "mean":
                    depths.append(sum(word_depths) / len(word_depths))
                elif mode == "max":
                    depths.append(max(word_depths))
        except Exception as e:
            logger.warning(f"Yngve parse failed on: {sent.text[:50]}... ({e})")

    if depths:
        try:
            val = sum(depths) / len(depths)
            return val
        except Exception as e:
            return 0.0
    else:
        logger.warning(f"No valid Yngve depths computed for text: {text[:50]}...")
        return 0.0


# Example usage
if __name__ == "__main__":
    s1 = "The book that the student who won the award borrowed is on the table."
    s2 = "The student won an award. He borrowed a book. The book is on the table."

    logger.info(f"Complex sentence Yngve depth (max): {compute_yngve_depth(s1, mode='max')}")
    logger.info(f"Simple sentence Yngve depth (max): {compute_yngve_depth(s2, mode='max')}")
