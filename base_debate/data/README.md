# Data

| File | Dataset | Questions | sha256 |
|---|---|---:|---|
| `gsm8k_test.json` | GSM8K, test | 1,319 | `5c5dd86c8fe66a82489d9a18de2be03e44f664c3062f86ebd695e3ef1879d96b` |
| `commonsenseqa_validation.json` | CommonsenseQA, validation | 1,221 | `0b5c5408df9ca388bd65fbf6baaaa04cba827197bc0638ade401b4e7e128bd8e` |
| `cs1qa_test_cleaned.jsonl` | CS1QA, test, cleaned subset | 1,847 | `6173b16f1e73b2f03eadbd39fbc6ed6ffa4898e6a01e6c89c5fb75e9d278c89e` |
| `mmlupro_test.json` | MMLU-Pro, test | 12,032 | `80dfff1da25628a1c6f6f7e401b6e107ea07eedc13677733aa001f026bf82d78` |

Every job checks the sha256 first (`scripts/check_data.py`), so all conditions use the same questions. The experiments
use 373 of the MMLU-Pro questions (`config/mmlupro_sf373_indices.txt`). `scripts/build_mmlupro.py` writes
`mmlupro_test.json` from the file in `single_agent/data/`.

Keep the LF line endings; other line endings change the sha256.
