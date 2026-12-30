"""Step 3 of iMAD: the 41 interpretable text features of the debate-decision classifier.

The features follow Table 5 (Appendix A.2) of the iMAD paper. The paper and its public repository do not include the
feature extractor or its word lists (hedge, certainty and contrast words), so the word lists and the grouping of
part-of-speech tags are defined in this file.

The order of the features is fixed (FEATURE_NAMES); the classifier is trained and applied with this order.
"""

import re

import spacy
import textstat

_NLP = spacy.load("en_core_web_sm")

QTYPE_PREFIXES = ["what", "where", "why", "how", "when", "who", "is", "are", "does", "do"]

# Word lists of this implementation (see the module docstring).
HEDGE_WORDS = [
    "maybe", "might", "could", "perhaps", "possibly", "likely", "seem", "seems",
    "seemed", "appear", "appears", "appeared", "probably", "suggest", "suggests",
    "suggested", "unsure", "uncertain", "unclear", "roughly", "approximately",
    "presumably", "arguably", "somewhat", "potentially", "guess", "assume",
    "assuming", "think", "thought", "believe", "believed", "seemingly", "may",
]
CERTAINTY_WORDS = [
    "definitely", "certainly", "clearly", "surely", "undoubtedly", "obviously",
    "absolutely", "unquestionably", "indeed", "confirm", "confirmed", "confident",
    "sure", "always", "never", "must", "exactly", "precisely", "certain",
]
CONTRAST_PHRASES = [
    "however", "but", "although", "though", "nevertheless", "nonetheless", "yet",
    "whereas", "while", "despite", "instead", "conversely", "on the other hand",
    "in contrast", "still", "rather",
]

FEATURE_NAMES = [
    # --- Input Question: surface-level statistics ---
    "QuestionToken", "AnswerToken", "question_named_entity_count",
    # --- Input Question: uncertainty-related lexical cues (question type) ---
    "qtype_what", "qtype_where", "qtype_why", "qtype_how", "qtype_when", "qtype_who",
    "qtype_is", "qtype_are", "qtype_does", "qtype_do", "qtype_other",
    # --- Input Question: syntactic ---
    "QSyntacticDepth",
    # --- Input Question: readability ---
    "Question_flesch_reading_ease", "Question_coleman_liau_index",
    # --- Input Question: POS counts ---
    "Question_num_nouns", "Question_num_verbs", "Question_num_adjs",
    # --- Initial Reasoning: uncertainty-related lexical cues ---
    "InitialConfidence", "InitialReason_HedgeCount", "InitialReason_CertaintyCount", "InitialReason_contrast",
    # --- Initial Reasoning: syntactic ---
    "InitialReason_SyntacticDepth",
    # --- Initial Reasoning: readability ---
    "InitialReason_flesch_reading_ease", "InitialReason_coleman_liau_index",
    # --- Initial Reasoning: POS counts ---
    "InitialReason_num_nouns", "InitialReason_num_verbs", "InitialReason_num_adjs",
    # --- Self-Critique: uncertainty-related lexical cues ---
    "NegativeConfidence", "NegativeReason_HedgeCount", "NegativeReason_CertaintyCount",
    "NegativeReason_contrast", "FinalConfidence",
    # --- Self-Critique: syntactic ---
    "NegativeReason_SyntacticDepth",
    # --- Self-Critique: readability ---
    "NegativeReason_flesch_reading_ease", "NegativeReason_coleman_liau_index",
    # --- Self-Critique: POS counts ---
    "NegativeReason_num_nouns", "NegativeReason_num_verbs", "NegativeReason_num_adjs",
]
assert len(FEATURE_NAMES) == 41, "Feature list must have exactly 41 entries (got {})".format(len(FEATURE_NAMES))


def _count_terms(text_lower, terms):
    """How often the given words or phrases occur."""
    count = 0
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        count += len(re.findall(pattern, text_lower))
    return count


def _token_depth(token):
    """Depth of a token in the dependency tree."""
    depth = 1
    node = token
    seen = {node.i}
    while node.head is not node and node.head.i not in seen:
        node = node.head
        seen.add(node.i)
        depth += 1
    return depth


def _text_block_features(text, prefix):
    """Compute {prefix}_SyntacticDepth / readability / POS counts for one
    text block (question, initial reasoning, or self-critique reasoning)."""
    text = text or ""
    stripped = text.strip()
    doc = _NLP(stripped) if stripped else _NLP("")
    real_tokens = [t for t in doc if not t.is_space and not t.is_punct]
    depth = max((_token_depth(t) for t in doc if not t.is_space), default=0)
    flesch = textstat.flesch_reading_ease(stripped) if stripped else 0.0
    coleman = textstat.coleman_liau_index(stripped) if stripped else 0.0
    num_nouns = sum(1 for t in doc if t.pos_ in ("NOUN", "PROPN"))
    num_verbs = sum(1 for t in doc if t.pos_ == "VERB")
    num_adjs = sum(1 for t in doc if t.pos_ == "ADJ")
    text_lower = stripped.lower()
    hedge = _count_terms(text_lower, HEDGE_WORDS)
    certainty = _count_terms(text_lower, CERTAINTY_WORDS)
    contrast = _count_terms(text_lower, CONTRAST_PHRASES)
    return {
        prefix + "_SyntacticDepth": float(depth),
        prefix + "_flesch_reading_ease": float(flesch),
        prefix + "_coleman_liau_index": float(coleman),
        prefix + "_num_nouns": float(num_nouns),
        prefix + "_num_verbs": float(num_verbs),
        prefix + "_num_adjs": float(num_adjs),
        prefix + "_HedgeCount": float(hedge),
        prefix + "_CertaintyCount": float(certainty),
        prefix + "_contrast": float(contrast),
        "_num_real_tokens_" + prefix: len(real_tokens),  # internal use only, dropped before return
    }


def _question_features(question):
    """The features computed from the question text."""
    question = question or ""
    stripped = question.strip()
    doc = _NLP(stripped) if stripped else _NLP("")
    num_tokens = sum(1 for t in doc if not t.is_space)
    num_entities = len(doc.ents)
    depth = max((_token_depth(t) for t in doc if not t.is_space), default=0)
    flesch = textstat.flesch_reading_ease(stripped) if stripped else 0.0
    coleman = textstat.coleman_liau_index(stripped) if stripped else 0.0
    num_nouns = sum(1 for t in doc if t.pos_ in ("NOUN", "PROPN"))
    num_verbs = sum(1 for t in doc if t.pos_ == "VERB")
    num_adjs = sum(1 for t in doc if t.pos_ == "ADJ")

    first_word_match = re.match(r"[A-Za-z]+", stripped.lower())
    first_word = first_word_match.group(0) if first_word_match else ""
    qtype = {"qtype_" + p: 0.0 for p in QTYPE_PREFIXES}
    qtype["qtype_other"] = 0.0
    if first_word in QTYPE_PREFIXES:
        qtype["qtype_" + first_word] = 1.0
    else:
        qtype["qtype_other"] = 1.0

    features = {
        "QuestionToken": float(num_tokens),
        "question_named_entity_count": float(num_entities),
        "QSyntacticDepth": float(depth),
        "Question_flesch_reading_ease": float(flesch),
        "Question_coleman_liau_index": float(coleman),
        "Question_num_nouns": float(num_nouns),
        "Question_num_verbs": float(num_verbs),
        "Question_num_adjs": float(num_adjs),
    }
    features.update(qtype)
    return features


def extract_features(question, final_answer_text, initial_reasoning, initial_confidence,
                      alternative_reasoning, alternative_confidence, final_confidence):
    """Return a dict with exactly the 41 FEATURE_NAMES keys, in order.

    Args:
        question: the raw question text.
        final_answer_text: the model's final_answer field (bare number or
            option letter/word) -- used only for AnswerToken, as in Table 5's "# of tokens in the model's final answer".
        initial_reasoning: the self-critique stage's initial CoT text.
        initial_confidence: float in [0, 1].
        alternative_reasoning: the forced counter-argument text.
        alternative_confidence: float in [0, 1].
        final_confidence: float in [0, 1].
    """
    feats = {}
    feats.update(_question_features(question))

    answer_doc = _NLP((final_answer_text or "").strip())
    feats["AnswerToken"] = float(sum(1 for t in answer_doc if not t.is_space))

    initial_block = _text_block_features(initial_reasoning, "InitialReason")
    for k in list(initial_block):
        if k.startswith("_num_real_tokens_"):
            del initial_block[k]
    feats.update(initial_block)
    feats["InitialConfidence"] = float(initial_confidence)

    negative_block = _text_block_features(alternative_reasoning, "NegativeReason")
    for k in list(negative_block):
        if k.startswith("_num_real_tokens_"):
            del negative_block[k]
    feats.update(negative_block)
    feats["NegativeConfidence"] = float(alternative_confidence)
    feats["FinalConfidence"] = float(final_confidence)

    ordered = {name: feats[name] for name in FEATURE_NAMES}
    missing = [name for name in FEATURE_NAMES if name not in feats]
    if missing:
        raise ValueError("Missing computed features: " + ", ".join(missing))
    return ordered
