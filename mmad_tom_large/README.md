# MMAD-ToM with larger models

The method of [`../mmad_tom`](../mmad_tom) with larger reviewers and a larger area chair. Prompts, rounds, sampling
settings, seeds and scoring are the same.

| Role | Model |
|---|---|
| Reviewer M | `mistralai/Mistral-Small-24B-Instruct-2501` |
| Reviewer P | `microsoft/phi-4` (14B) |
| Reviewer Q | `Qwen/Qwen2.5-32B-Instruct` |
| Area chair | `meta-llama/Llama-3.3-70B-Instruct` |
| CS1QA judge | `Qwen/Qwen3.5-9B` |

Two points differ from `../mmad_tom`:

- **Answer reading in R0.** For GSM8K, CommonsenseQA and MMLU-Pro, the final answer may also be written as a tag or a
  heading (`<Final answer>`, `### Final answer:`), a form that phi-4 uses. This is read only if the output has no plain
  `Final answer:` line.
- **Loading of the models.** The reviewers and the area chair take turns on the GPUs (`scripts/slurm/common.sh`). This does
  not change any request: a round starts only when the previous one is finished for every question.

## Run

One job uses four 80 GB GPUs, all models in bf16. Llama-3.3-70B needs approved access on Hugging Face and about 141 GB of disk space.

```bash
bash scripts/download_models.sh                        # once, with internet access
python3 scripts/check_models.py
python3 tests/test_pipeline.py                         # offline check, no GPU
sbatch scripts/slurm/pilot.sbatch                      # 5 questions per dataset
SEED=0 bash scripts/slurm/submit_sequential.sh         # full run; then SEED=1 and SEED=2
```

Output: `runs/full/seed<k>/<benchmark>/`, with the same files as in `../mmad_tom`.
