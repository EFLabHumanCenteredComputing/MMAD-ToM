# Data

| File | Dataset | Questions | sha256 |
|---|---|---:|---|
| `GSM8K_test_1319.json` | GSM8K, test | 1,319 | `5c5dd86c8fe66a82489d9a18de2be03e44f664c3062f86ebd695e3ef1879d96b` |
| `CommonsenseQA_validation_1221.json` | CommonsenseQA, validation | 1,221 | `0b5c5408df9ca388bd65fbf6baaaa04cba827197bc0638ade401b4e7e128bd8e` |
| `CS1QA_cleaned_subset_1847.jsonl` | CS1QA, test, cleaned subset | 1,847 | `3f9340a6c7036319d4899f3be670dc72c388620e894766f3e48feb0453830ed2` |
| `MMLUPro_test_12032_with_category.json` | MMLU-Pro, test | 12,032 | `62309471aa2a4a470dff9663cac181967deec10adaf78a219e37d4e7022195ba` |

The index of a question is its position in the file. `scripts/check_data.py` checks the sha256. The experiments use 373 of
the MMLU-Pro questions (`config/mmlupro_sf373_indices.txt`). Keep the LF line endings; other line endings change the sha256.
