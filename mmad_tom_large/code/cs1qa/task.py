"""CS1QA adapter: data, answer extraction, answer comparison and scoring."""

import json
from pathlib import Path
from typing import Dict, List

from cs1qa import answer_extraction as X     # free text in the declared slot; a truncated output has no answer

NAME = "cs1qa"                 # key in prompts/tasks.json
FOLDER = "cs1qa"
LABEL = "CS1QA"
SPLIT = "test (test_cleaned.jsonl)"
DATA_FILE = "cs1qa_test_cleaned.jsonl"
EXPECTED_N = 1847
COMPARE = "judge"              # free-text answers are compared by one judge call (prompts/cs1qa/answer_match_user.txt)
SCORING = "judge"              # correct <=> the judge labels the run-time answer CORRECT (single-agent CS1QA judge prompt)
ANSWER_DISPLAY_CHARS = 1200    # answers shown in later prompts are clipped


def load_items(path: Path) -> List[Dict]:
    """Cleaned CS1QA test split, one JSON object per line with question, code, answer; the id is the line index.
    Later rounds see the question followed by the code."""
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [{"index": i, "id": f"cs1qa-test-{i}", "source_id": f"cs1qa:test:{i}",
             "question": f"{r['question']}\n\n<Code Context>\n{r['code']}",
             "s0_fields": {"question": r["question"], "code": r["code"]},
             "judge_fields": {"question": r["question"], "code": r["code"]},
             "question_type": r.get("questionType"), "gold": r["answer"]} for i, r in enumerate(rows)]
