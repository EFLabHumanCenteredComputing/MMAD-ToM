"""MMLU-Pro adapter: data, prompt rendering, answer extraction, comparison and scoring."""

import json
import re
from pathlib import Path
from typing import Dict, List

from mmlupro import answer_extraction as X     # one option letter A-J in the declared answer slot

NAME = "mmlupro"               # key in prompts/tasks.json
FOLDER = "mmlupro"
LABEL = "MMLU-Pro"
SPLIT = "test"
DATA_FILE = "mmlupro_test.json"
EXPECTED_N = 12032
COMPARE = "letter"             # answers are compared by code: the same option letter (the area chair's solves)
SCORING = "exact"              # correct <=> run-time letter == gold letter
ANSWER_DISPLAY_CHARS = None
LETTERS = "ABCDEFGHIJ"
_CHOICE_LINE = re.compile(r"^([A-J])\.\s*\{\{choice_[A-J]\}\}\s*$")
_PLACEHOLDERS = ["{{question}}"] + ["{{choice_%s}}" % c for c in LETTERS]


def load_items(path: Path) -> List[Dict]:
    """MMLU-Pro test split (the file) as a JSON list of {question_id, question, options, answer, category}.
    Questions have 3 to 10 options; later rounds see the question followed by its options."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        opts = r["options"]
        letters = LETTERS[:len(opts)]
        block = "\n".join(f"{l}. {o}" for l, o in zip(letters, opts))
        items.append({"index": i, "id": f"mmlupro-test-{i}", "source_id": r["question_id"], "category": r.get("category"),
                      "question": f"{r['question']}\n\nChoices:\n{block}", "options": opts, "letters": letters,
                      "s0_fields": {"question": r["question"]}, "gold": r["answer"].strip().upper()})
    return items


def render_template(template: str, item: Dict) -> str:
    """S0: the MMLU-Pro rendering. The question is substituted, each used choice line gets its
    option text, and unused choice lines (questions with fewer than 10 options) are dropped entirely."""
    text = template.replace("{{question}}", item["s0_fields"]["question"])
    out = []
    for line in text.split("\n"):
        m = _CHOICE_LINE.match(line)
        if not m:
            out.append(line)
        elif LETTERS.index(m.group(1)) < len(item["options"]):
            out.append(f"{m.group(1)}. {item['options'][LETTERS.index(m.group(1))]}")
    text = "\n".join(out)
    if any(p in text.replace(item["s0_fields"]["question"], "") for p in _PLACEHOLDERS):
        raise ValueError(f"{item['id']}: unresolved placeholder in the prompt")
    return text


def valid_answer(item: Dict, answer: str) -> bool:
    """An answer is an option the question actually has (a letter beyond the last option counts as no answer)."""
    return answer in item["letters"]
