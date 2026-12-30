#!/bin/bash
# Submit the full MMAD-ToM without Theory of Mind run as a chain: one job (2 GPUs) per benchmark, each starting only after the previous one has
# ended (Slurm --dependency=afterany). One command submits all of them; nothing runs in parallel.
#   bash scripts/slurm/submit_sequential.sh                         # gsm8k -> commonsenseqa -> cs1qa -> mmlupro
#   bash scripts/slurm/submit_sequential.sh cs1qa mmlupro           # only these, in this order
# If a job fails or hits its time limit, the next one still starts; resubmit the failed benchmark afterwards
# (bash scripts/slurm/submit_sequential.sh <benchmark>): it resumes from the saved records.
# Needs the finished MMAD-ToM full run (../mmad_tom/runs/full/seed0/<benchmark>): Phase 0 is copied from it.
set -euo pipefail
cd "$(dirname "$0")/../.."
prev=""
for b in ${@:-gsm8k commonsenseqa cs1qa mmlupro}; do
  source "config/$b.env"
  id=$(sbatch --parsable ${prev:+--dependency=afterany:$prev} --job-name="notom_$b" --time="$FULL_TIME" \
       --output="slurm-%x-%j.out" scripts/slurm/run.sbatch "$b")
  echo "[submit] $b: job $id${prev:+ (starts after job $prev)}"
  prev=$id
done
squeue -u "$USER"
