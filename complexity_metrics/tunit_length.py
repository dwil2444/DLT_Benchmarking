from complexity_metrics import get_nlp


CLAUSE_DEPS = {
    "ccomp", "xcomp", "advcl", "relcl", "acl", "acl:relcl",
    "parataxis", "conj", "root"
}


def compute_mean_tunit_length(text: str, lang: str = "en") -> float:
    """
    Compute the mean length of T-units (approximated as clauses).
    Each T-unit = clause span detected from dependency relations.

    Args:
        text (str): Input sentence.
        lang (str): Language code for spaCy parser ("en", "fr", "de", "it").
                    Defaults to "en".

    Returns:
        float: Mean length of T-units in words. 0.0 if no units.
    """
    return mean_tunit_length_from_doc(get_nlp(lang)(text))


def mean_tunit_length_from_doc(doc) -> float:
    tunit_lengths = []

    for sent in doc.sents:
        # Start with sentence root as main clause
        units = [sent.root]

        # Add other clause heads based on dependency labels
        for token in sent:
            if token.dep_ in CLAUSE_DEPS and token != sent.root:
                units.append(token)

        # For each clause head, count words in its subtree
        for head in units:
            subtree_tokens = [t for t in head.subtree if not t.is_punct]
            tunit_lengths.append(len(subtree_tokens))

    return sum(tunit_lengths) / len(tunit_lengths) if tunit_lengths else 0.0
