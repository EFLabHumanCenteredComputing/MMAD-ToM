# Prompts of MMAD-ToM with larger models

The files are identical to those in `../../mmad_tom/prompts/` (checked by `tests/test_pipeline.py`).

The code only fills placeholders; every text sent to a model is in this folder.

| File | Used for |
|---|---|
| `<benchmark>/s0_reviewer_user.txt` | R0: a reviewer solves the question alone |
| `<benchmark>/area_chair_solve_user.txt` | the area chair's own solves |
| `shared/reviewer_system.txt` | system prompt of the reviewers in R1–R5 |
| `shared/peer_round_user.txt` | R1, R3, R5: peer round with the Theory-of-Mind steps (PeerToM) |
| `shared/peer_entry.txt` | one peer inside the peer-round prompt |
| `shared/after_area_chair_note.txt` | note in R3 and R5: every agent has received guidance from the area chair |
| `shared/area_chair_round_user.txt` | R2, R4: a reviewer reads its guidance |
| `shared/area_chair_system.txt` | system prompt of the guidance call |
| `shared/area_chair_guidance_user.txt` | R2, R4: the area chair reasons about each reviewer (ChairToM) and writes the guidance |
| `shared/reviewer_entry.txt` | one reviewer inside the guidance prompt |
| `shared/area_chair_previous_guidance.txt` | R4: the guidance given in R2 |
| `shared/area_chair_status_*.txt` | how the area chair's solution was reached (two of two solves agree, two of three, or none) |
| `shared/area_chair_one_reviewer.txt` | output format when guidance for one reviewer only is requested |
| `cs1qa/answer_match_user.txt` | CS1QA: do two area-chair answers mean the same? |
| `cs1qa/judge_user.txt` | CS1QA: grading |
| `tasks.json` | per benchmark: task name, format of the FINAL line, answer rules |
