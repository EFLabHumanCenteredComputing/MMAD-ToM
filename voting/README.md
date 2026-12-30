# Team answer by majority vote

One answer per question from the three reviewers, with the same rule for every method:

1. If at least two answers are the same, that answer is the team answer.
2. If all three differ, one is picked at random with a fixed seed, as in Becker et al. (arXiv 2502.19559) and Agrawal et al.
   (arXiv 2510.02377).

Two answers are the same if they are the same number (GSM8K), the same option letter (CommonsenseQA, MMLU-Pro), or have the
same meaning (CS1QA). For CS1QA, Qwen3.5-9B decides this with the prompt in `prompts/`. The vote never uses the gold answer.
A missing answer matches nothing and is picked only if all three are missing.

The vote is computed for R0 and R5 (iMAD: first and final answer).

```bash
python vote.py pairs                  # CS1QA answer pairs that need the model
sbatch match_cs1qa.sbatch             # one GPU: do the two answers mean the same?
python vote.py table                  # results/votes.md, results/votes.json
python test_vote.py                   # offline check
```

`vote.py` looks for finished runs in the folders next to this one (`RUNS` at the top of the file) and skips runs that are not there.
