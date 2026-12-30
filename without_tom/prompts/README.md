# Prompts of MMAD-ToM without Theory of Mind

The files have the same names and uses as in `../../mmad_tom/prompts/`. Three of them differ:

| File | Difference |
|---|---|
| `shared/peer_round_user.txt` | no Theory-of-Mind steps and no ANALYSIS section |
| `shared/area_chair_guidance_user.txt` | no Theory-of-Mind step and no THEORY OF MIND section; the guidance instructions are the same |
| `shared/area_chair_one_reviewer.txt` | no THEORY OF MIND section |

Everything else is identical (checked by `tests/test_pipeline.py`).
