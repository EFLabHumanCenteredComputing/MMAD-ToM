#!/bin/bash
# Submit the full run of MMAD-ToM with larger models as a chain: one job (4 A100s) per target, each starting only after the previous one has
# ended (Slurm --dependency=afterany). One command submits all of them; nothing runs in parallel.
#   SEED=0 bash scripts/slurm/submit_sequential.sh             # gsm8k -> commonsenseqa -> cs1qa -> mmlupro
#   SEED=0 bash scripts/slurm/submit_sequential.sh cs1qa mmlupro            # only these, in this order
# If a job fails or hits its time limit, the next one still starts; resubmit the failed target afterwards
# (SEED=<K> bash scripts/slurm/submit_sequential.sh <target>): it resumes from the saved records.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${SEED:-}" in 0|1|2) export SEED ;; *) echo "[error] set SEED=0, 1 or 2"; exit 1 ;; esac
prev=""
for t in ${@:-gsm8k commonsenseqa cs1qa mmlupro}; do
  source "config/$t.env"
  id=$(sbatch --parsable ${prev:+--dependency=afterany:$prev} --job-name="large_s${SEED}_$t" --time="$FULL_TIME" \
       --output="slurm-%x-%j.out" scripts/slurm/run.sbatch "$t")
  echo "[submit] $t: job $id${prev:+ (starts after job $prev)}"
  prev=$id
done
squeue -u "$USER"
