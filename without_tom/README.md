# MMAD-ToM without Theory of Mind

Ablation of [`../mmad_tom`](../mmad_tom). The rounds and the area chair stay, but nobody is asked to reason about the others:
the peer rounds have no PeerToM steps and the area chair writes its guidance without the ChairToM step. Everything else is
the same, and the R0 answers are copied from the MMAD-ToM run.

## Run

One job uses two 80 GB GPUs. The MMAD-ToM run must be finished (`../mmad_tom/runs/full/seed0/`); another location can be
given with `S0_FROM=<run folder>`.

```bash
python3 tests/test_pipeline.py                         # offline check, no GPU
sbatch scripts/slurm/pilot.sbatch                      # 5 questions per dataset
bash scripts/slurm/submit_sequential.sh                # full run
```

Output: `runs/full/<benchmark>/`, with the same files as in `../mmad_tom`.
