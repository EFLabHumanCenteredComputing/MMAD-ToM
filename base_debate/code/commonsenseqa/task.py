"""CommonsenseQA adapter: data, answer extraction, answer comparison and scoring."""

import json
from pathlib import Path
from typing import Dict, List

from commonsenseqa import answer_extraction as X     # one option letter A-E in the declared answer slot

NAME = "csqa"                  # key in prompts/tasks.json
FOLDER = "commonsenseqa"
LABEL = "CommonsenseQA"
SPLIT = "validation"
DATA_FILE = "commonsenseqa_validation.json"
EXPECTED_N = 1221
COMPARE = "letter"             # answers are compared by code: the same option letter (the area chair's solves)
SCORING = "exact"              # correct <=> run-time letter == answerKey
ANSWER_DISPLAY_CHARS = None


def load_items(path: Path) -> List[Dict]:
    """CommonsenseQA validation split as a JSON list of {id, question, choices: {label, text}, answerKey}.
    Later rounds see the question followed by its choices; S0 fills the single-agent prompt."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        choices = dict(zip(labels, texts))
        fields = {"question": r["question"]}
        fields.update({f"choice_{l}": choices.get(l, "") for l in "ABCDE"})   # a missing option is filled with ""
        block = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        items.append({"index": i, "id": f"csqa-val-{i}", "source_id": r["id"],
                      "question": f"{r['question']}\n\nChoices:\n{block}", "stem": r["question"], "choices": choices,
                      "s0_fields": fields, "gold": r["answerKey"].strip().upper()})
    return items
