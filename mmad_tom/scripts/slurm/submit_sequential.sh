#!/bin/bash
# Submit the full MMAD-ToM run of ONE seed as a chain: one job (2 GPUs) per benchmark, each starting only
# after the previous one has ended (Slurm --dependency=afterany); nothing runs in parallel.
#   SEED=0 bash scripts/slurm/submit_sequential.sh                  # gsm8k -> commonsenseqa -> cs1qa -> mmlupro
#   SEED=0 bash scripts/slurm/submit_sequential.sh cs1qa mmlupro    # only these, in this order
# If a job fails or hits its time limit, the next one still starts; resubmit the failed benchmark afterwards
# (SEED=<same seed> bash scripts/slurm/submit_sequential.sh <benchmark>): it resumes from the saved records.
set -euo pipefail
case "${SEED:-}" in
  0|1|2) ;;
  *) echo "[error] set SEED to 0, 1 or 2, e.g.: SEED=0 bash scripts/slurm/submit_sequential.sh"; exit 1 ;;
esac
cd "$(dirname "$0")/../.."
prev=""
for b in ${@:-gsm8k commonsenseqa cs1qa mmlupro}; do
  source "config/$b.env"
  id=$(sbatch --parsable ${prev:+--dependency=afterany:$prev} --job-name="mmad_s${SEED}_$b" --time="$FULL_TIME" \
       --export=ALL,SEED="$SEED" --output="slurm-%x-%j.out" scripts/slurm/run.sbatch "$b")
  echo "[submit] seed $SEED, $b: job $id${prev:+ (starts after job $prev)}"
  prev=$id
done
squeue -u "$USER"
