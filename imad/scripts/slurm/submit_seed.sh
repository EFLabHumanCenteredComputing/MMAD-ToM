#!/bin/bash
# Full run of one seed: one job per dataset, one after the other (1 GPU in use at a time).
#   SEED=0 bash scripts/slurm/submit_seed.sh                  all four datasets
#   SEED=0 bash scripts/slurm/submit_seed.sh gsm8k cs1qa      only these
# Finished questions are skipped, so the same command continues a run that stopped.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${SEED:-}" in 0|1|2) ;; *) echo "[error] SEED=0, 1 or 2"; exit 1 ;; esac
for a in M P Q; do [ -f "classifier/$a/training.json" ] || { echo "[error] classifier $a is not trained yet"; exit 1; }; done
export SEED; prev=""
for b in ${@:-gsm8k commonsenseqa mmlupro cs1qa}; do
  prev=$(sbatch --parsable ${prev:+--dependency=afterany:$prev} --export=ALL,SEED --time=1-00:00:00 --job-name="imad_s${SEED}_$b" \
         --output="slurm-%x-%j.out" scripts/slurm/run.sbatch "$b")
  echo "seed $SEED $b: job $prev"
done
