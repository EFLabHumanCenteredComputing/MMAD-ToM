# MMAD-ToM without the area chair

Ablation of [`../mmad_tom`](../mmad_tom). There are no area-chair solves, no guidance and no area-chair rounds: all five
rounds are peer rounds with the Theory-of-Mind steps (PeerToM). Everything else is the same, and the R0 answers are
copied from the MMAD-ToM run.

## Run

One job uses one 80 GB GPU. The MMAD-ToM run must be finished (`../mmad_tom/runs/full/seed0/`); another location can be
given with `S0_FROM=<run folder>`.

```bash
python3 tests/test_pipeline.py                         # offline check, no GPU
sbatch scripts/slurm/pilot.sbatch                      # 5 questions per dataset
bash scripts/slurm/submit_sequential.sh                # full run
```

Output: `runs/full/<benchmark>/`, with the same files as in `../mmad_tom`.
