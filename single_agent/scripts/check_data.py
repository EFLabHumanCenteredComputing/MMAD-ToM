"""Check that a benchmark's data file in data/ is complete and unchanged (sha256), before any GPU work. No model calls.

    python3 scripts/check_data.py <gsm8k|commonsenseqa|cs1qa|mmlupro>
"""

import hashlib
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = {
    "gsm8k": ("GSM8K_test_1319.json", "5c5dd86c8fe66a82489d9a18de2be03e44f664c3062f86ebd695e3ef1879d96b"),
    "commonsenseqa": ("CommonsenseQA_validation_1221.json", "0b5c5408df9ca388bd65fbf6baaaa04cba827197bc0638ade401b4e7e128bd8e"),
    "cs1qa": ("CS1QA_cleaned_subset_1847.jsonl", "3f9340a6c7036319d4899f3be670dc72c388620e894766f3e48feb0453830ed2"),
    "mmlupro": ("MMLUPro_test_12032_with_category.json", "62309471aa2a4a470dff9663cac181967deec10adaf78a219e37d4e7022195ba"),
}

if __name__ == "__main__":
    name, want = FILES[sys.argv[1]]
    p = DATA / name
    if not p.exists():
        sys.exit(f"[data] missing {p}")
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        sys.exit(f"[data] {p}: sha256 {got[:12]}... is not the expected file ({want[:12]}...)")
    print(f"[data] {p.name}: sha256 ok")
