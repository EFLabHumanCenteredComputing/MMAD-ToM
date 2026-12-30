#!/bin/bash
# Submit the full single-agent run: one job (1 GPU) per benchmark, with the time limit of config/<benchmark>.env.
#   SEED=1 bash scripts/slurm/submit_all.sh                       # all four benchmarks
#   SEED=1 bash scripts/slurm/submit_all.sh gsm8k commonsenseqa   # only these
# Run it from this folder. A job that stops early can be resubmitted: it resumes.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${SEED:-}" in 0|1|2) ;; *) echo "[error] set SEED to 0, 1 or 2, e.g.: SEED=1 bash $0"; exit 1 ;; esac
export SEED
for b in ${@:-gsm8k commonsenseqa cs1qa mmlupro}; do
  source "config/$b.env"
  sbatch --export=ALL,SEED --job-name="sa_s${SEED}_$b" --time="$FULL_TIME" --output="slurm-%x-%j.out" scripts/slurm/run.sbatch "$b"
done
squeue -u "$USER"
