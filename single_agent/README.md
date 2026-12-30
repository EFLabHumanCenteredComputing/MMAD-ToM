# Single agent

Each small model answers every question alone, with chain of thought and self-reflection. There are no peers, no area chair
and no system message.

- **R0**: the model writes Reasoning, Initial answer, Reflection and Final answer (`prompts/<benchmark>/round0.txt`).
- **R1–R5**: the same prompt, followed by the model's own reasoning and final answer of the previous round
  (`prompts/shared/previous_answer.txt`).

Drift here means that a model gives up a correct answer while it reflects on its own work.

| Setting | Value |
|---|---|
| Models | Mistral-7B-Instruct-v0.3 (M), Phi-4-mini-instruct (P), Qwen2.5-7B-Instruct (Q) |
| Sampling | temperature 0.3, top-p 0.9, at most 2,048 tokens (CS1QA: 1,024) |
| Scoring | exact match; CS1QA: Qwen3.5-9B as the judge, temperature 0 |
| Not counted as correct | outputs without an answer, and CS1QA outputs cut off at the token limit |

## Run

One job uses one 80 GB GPU and serves one model at a time.

```bash
bash scripts/download_models.sh                        # once, with internet access
python3 tests/test_single_agent.py                     # offline check, no GPU
sbatch scripts/slurm/pilot.sbatch                      # 5 questions per dataset
SEED=0 bash scripts/slurm/submit_sequential.sh         # full run; then SEED=1 and SEED=2
```

Output: `runs/full/<benchmark>/` for seed 0 and `runs/full/seed<k>/<benchmark>/` for seeds 1 and 2, with
`records/<M|P|Q>/<index>.json`, `CHECK.md` and `analysis/REPORT.md`.

## Files

```
code/run_single_agent.py   generation and CS1QA grading
code/sa_common.py          data loading, prompt filling, answer reading
code/analyze.py            Acc, DR, RR per round with 95% intervals
prompts/                   all prompt texts
scripts/                   data, model and run checks; scripts/slurm/ holds the job files
```
