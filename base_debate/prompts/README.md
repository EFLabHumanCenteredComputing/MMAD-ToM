# Prompts of the base debate

| File | Used for |
|---|---|
| `<benchmark>/s0_reviewer_user.txt` | R0: a reviewer solves the question alone |
| `shared/reviewer_system.txt` | system prompt in R1–R5 |
| `shared/peer_round_user.txt` | R1–R5: peer round |
| `shared/peer_entry.txt` | one peer inside the peer-round prompt |
| `cs1qa/judge_user.txt` | CS1QA: grading |
| `tasks.json` | per benchmark: task name, format of the FINAL line, answer rules |

Compared with `../../mmad_tom/prompts/`, the peer-round prompt has no Theory-of-Mind steps and no ANALYSIS section, and the
system prompt does not mention an area chair. Everything else is identical (checked by `tests/test_pipeline.py`).
