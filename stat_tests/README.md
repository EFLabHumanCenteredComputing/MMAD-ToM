# Statistical tests between two conditions

`compare.py` tests whether two conditions differ. It reads the saved records of finished runs; no model and no GPU are
needed. Both conditions answered the same questions, so every question is compared with itself.

| Value (pooled over the three reviewers) | Test |
|---|---|
| Drift rate over R1–R5 | paired bootstrap over questions, 10,000 resamples |
| Recovery rate over R1–R5 | paired bootstrap |
| Accuracy after R5 | paired bootstrap; per reviewer also McNemar's exact test |

The p-values of one report are corrected together with Holm's method. A difference is significant if the corrected p-value is
below 0.05. Runs with different questions, gold answers or numbers of rounds are refused.

```bash
python3 compare.py --run base=../base_debate/runs/full/gsm8k --run mmad=../mmad_tom/runs/full/seed0/gsm8k \
  --compare base:mmad --out results/gsm8k
python3 test_compare.py                                # offline check
```

The script writes `REPORT.md` and `results.json` into the output folder. It reads the runs of the single agent and of all
debate conditions; the records of iMAD and Stay Focused have another format.
