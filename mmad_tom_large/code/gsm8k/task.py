"""GSM8K adapter: data, answer extraction, answer comparison and scoring."""

import json
from pathlib import Path
from typing import Dict, List

from gsm8k import answer_extraction as X     # numbers: the Final answer line (S0) and the FINAL line (R1-R5)
from mmad.parsing import normalize_number

NAME = "gsm8k"                 # key in prompts/tasks.json
FOLDER = "gsm8k"
LABEL = "GSM8K"
SPLIT = "test"
DATA_FILE = "gsm8k_test.json"
EXPECTED_N = 1319
COMPARE = "number"             # answers are compared by code: the same numeric value (the area chair's solves)
SCORING = "exact"              # correct <=> run-time answer == gold number
ANSWER_DISPLAY_CHARS = None    # answers are shown in full


def load_items(path: Path) -> List[Dict]:
    """GSM8K test split as a JSON list of {question, answer}; the gold number is the text after ####.
    The question id is the list index."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [{"index": i, "id": f"gsm8k-test-{i}", "source_id": i, "question": r["question"],
             "s0_fields": {"question": r["question"]}, "gold": normalize_number(r["answer"].split("####")[-1]) or ""}
            for i, r in enumerate(rows)]
