# Base debate

A debate without an area chair and without Theory of Mind. After answering alone (R0), each reviewer reads its own previous
answer and the other two reviewers' previous answers in every round (R1–R5) and answers again.

Models, sampling settings, seeds, peer order, answer reading and scoring are those of [`../mmad_tom`](../mmad_tom). The R0
answers are copied from the MMAD-ToM run with the same seed, so both conditions start from the same answers.

## Run

One job uses one 80 GB GPU. The MMAD-ToM run of the same seed must be finished (`../mmad_tom/runs/full/seed<k>/`);
another location can be given with `S0_FROM=<run folder>`.

```bash
python3 tests/test_pipeline.py                         # offline check, no GPU
sbatch scripts/slurm/pilot.sbatch                      # 5 questions per dataset
SEED=0 bash scripts/slurm/submit_sequential.sh         # full run; then SEED=1 and SEED=2
```

Output: `runs/full/<benchmark>/` for seed 0 and `runs/full/seed<k>/<benchmark>/` for seeds 1 and 2, with the same files as in
`../mmad_tom`.
