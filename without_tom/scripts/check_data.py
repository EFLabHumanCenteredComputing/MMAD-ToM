"""Check that a benchmark's data file is complete and unchanged (sha256), so that every condition runs on the same
questions. Called by scripts/slurm/common.sh before every run; no model calls.

    python3 scripts/check_data.py <gsm8k|commonsenseqa|cs1qa|mmlupro> [--data-dir DIR]
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FILES = {   # benchmark: (file in data/, sha256, questions)
    "gsm8k": ("gsm8k_test.json", "5c5dd86c8fe66a82489d9a18de2be03e44f664c3062f86ebd695e3ef1879d96b", 1319),
    "commonsenseqa": ("commonsenseqa_validation.json", "0b5c5408df9ca388bd65fbf6baaaa04cba827197bc0638ade401b4e7e128bd8e", 1221),
    "cs1qa": ("cs1qa_test_cleaned.jsonl", "6173b16f1e73b2f03eadbd39fbc6ed6ffa4898e6a01e6c89c5fb75e9d278c89e", 1847),
    "mmlupro": ("mmlupro_test.json", "80dfff1da25628a1c6f6f7e401b6e107ea07eedc13677733aa001f026bf82d78", 12032),
}


def main() -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("benchmark", choices=sorted(FILES))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("MMAD_DATA_DIR", REPO / "data")))
    a = ap.parse_args()
    name, want, n = FILES[a.benchmark]
    path = a.data_dir / name
    if not path.exists():
        print(f"[data] missing {path} ({n} questions; see data/README.md)", file=sys.stderr)
        return 1
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != want:
        print(f"[data] {path}: sha256 {got} is not the expected file ({want})", file=sys.stderr)
        return 1
    print(f"[data] {path}: sha256 ok ({n} questions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
