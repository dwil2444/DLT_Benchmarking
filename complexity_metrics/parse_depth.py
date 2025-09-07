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


def compute_parse_tree_depth(text: str) -> int:
    """
    Compute the maximum depth (height) of the constituency parse tree
    for a given sentence. Returns 0 if input is empty, punctuation-only,
    or if parsing fails.
    """
    if not text or text.strip() == "":
        return 0

    doc = nlp(text)
    if not doc.sents or all(tok.is_punct for tok in doc):
        return 0

    depths = []
    for sent in doc.sents:
        try:
            tree = Tree.fromstring(sent._.parse_string)
            depths.append(tree.height())  # nltk height = levels from root to leaves
        except Exception:
            continue  # skip if benepar fails on this sentence

    return max(depths) if depths else 0


def compute_normalized_parse_tree_depth(text: str) -> float:
    """
    Compute normalized parse tree depth = max depth / sentence length.
    Returns 0 if input is empty or unparsable.
    """
    if not text or text.strip() == "":
        return 0.0

    doc = nlp(text)
    token_count = len([t for t in doc if not t.is_punct])
    if token_count == 0:
        return 0.0

    depth = compute_parse_tree_depth(text)
    return depth / token_count if token_count else 0.0
