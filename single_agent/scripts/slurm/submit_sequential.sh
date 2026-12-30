#!/bin/bash
# Submit the full single-agent run as a chain: one job (1 GPU) per benchmark, each starting only after the previous one has
# ended (Slurm --dependency=afterany). One command submits all of them; nothing runs in parallel.
#   SEED=1 bash scripts/slurm/submit_sequential.sh                         # gsm8k -> commonsenseqa -> cs1qa -> mmlupro
#   SEED=1 bash scripts/slurm/submit_sequential.sh cs1qa mmlupro           # only these, in this order
# If a job fails or hits its time limit, the next one still starts; resubmit the failed benchmark afterwards
# (SEED=<k> bash scripts/slurm/submit_sequential.sh <benchmark>): it resumes from the saved records.
# Chain several seeds on one GPU:
#   SEED=1 bash scripts/slurm/submit_sequential.sh
#   SEED=2 AFTER_JOB=$(cat .last_job) bash scripts/slurm/submit_sequential.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${SEED:-}" in 0|1|2) ;; *) echo "[error] set SEED to 0, 1 or 2, e.g.: SEED=1 bash $0"; exit 1 ;; esac
export SEED
prev="${AFTER_JOB:-}"                  # AFTER_JOB=<job id>: the first job waits for that job
for b in ${@:-gsm8k commonsenseqa cs1qa mmlupro}; do
  source "config/$b.env"
  id=$(sbatch --parsable ${prev:+--dependency=afterany:$prev} --export=ALL,SEED --job-name="sa_s${SEED}_$b" --time="$FULL_TIME" \
       --output="slurm-%x-%j.out" scripts/slurm/run.sbatch "$b")
  echo "[submit] $b: job $id${prev:+ (starts after job $prev)}"
  prev=$id
done
echo "$prev" > .last_job               # so the next chain can wait for this one: AFTER_JOB=$(cat .last_job)
squeue -u "$USER"
