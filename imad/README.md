# Baseline: iMAD

Implementation of iMAD (Fan et al., arXiv 2511.11306). One model works alone and plays every role:

1. **Self-critique.** The model answers, argues for an alternative answer, and gives a final answer.
2. **Features.** 41 text features are computed from the question, the reasoning and the self-critique.
3. **Decision.** A small classifier decides whether the question needs a debate.
4. **Debate.** The same model plays an affirmative side, a negative side and a judge for at most five rounds.

Questions without a debate keep the answer of step 1. The three small models are run separately and their answers are not combined.

## Settings

| Setting | Value |
|---|---|
| Models | Mistral-7B-Instruct-v0.3, Phi-4-mini-instruct, Qwen2.5-7B-Instruct |
| Sampling | temperature 0.3, top-p 0.9, 2,048 tokens, seeds 0, 1, 2 (paper: temperature 0, 512 tokens) |
| Classifier | the authors' network and loss (`code/official/`), one per model, trained on 1,000 PubMedQA questions (80% training, 20% held out) |
| Decision threshold | best macro F1 on the held-out part; the decision at the paper's 0.7 is also saved |
| Questions | GSM8K 1,319; CommonsenseQA 1,221; CS1QA 1,847; MMLU-Pro 373 |
| CS1QA grading | Qwen3.5-9B, temperature 0 |

The sampling settings are those of all other conditions of our study.

The paper and its repository do not include some details. We set these ourselves:

- the word lists and part-of-speech groups behind the text features (`code/feature_extractor.py`),
- the headings of the self-critique reply,
- how often an unreadable reply is requested again: 5 times for the self-critique and the two debaters, 10 times for the judge.

## Run

One job uses one 80 GB GPU. The iMAD code has its own Python 3.12 environment; the models are served from the vLLM environment.

```bash
bash scripts/setup_env.sh                              # once, with internet access
sbatch scripts/slurm/train.sbatch                      # tests, then one classifier per model
sbatch scripts/slurm/pilot.sbatch                      # 20 questions per dataset
SEED=0 bash scripts/slurm/submit_seed.sh               # full run; then SEED=1 and SEED=2
python code/analyze.py runs/full --seeds               # mean and SD over the seeds: runs/full/SEEDS.md
```

Offline check without a GPU: `python tests/test_offline.py`.

Output: `runs/full/seed<k>/<dataset>/` with `CHECK.md`, `REPORT.md`, `metrics.json` and `per_question.csv`. Drift and recovery
compare the first answer (before any debate) with the final answer.
