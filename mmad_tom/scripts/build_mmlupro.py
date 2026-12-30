"""Build data/mmlupro_test.json in the format the MMLU-Pro adapter reads ({question_id, question, options, answer,
category}) from a JSON list with {id, question, choices, answerKey, category}. Order and content stay the same.

    python3 scripts/build_mmlupro.py [--src FILE] [--out data/mmlupro_test.json]
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=REPO.parent / "single_agent" / "data" / "MMLUPro_test_12032_with_category.json")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "mmlupro_test.json")
    a = ap.parse_args()
    rows = json.loads(a.src.read_text(encoding="utf-8"))
    out = [{"question_id": r["id"], "question": r["question"], "options": r["choices"]["text"],
            "answer": r["answerKey"], "category": r.get("category")} for r in rows]
    a.out.write_bytes(json.dumps(out).encode("utf-8"))
    print(f"wrote {a.out} ({len(out)} questions)")


if __name__ == "__main__":
    main()
