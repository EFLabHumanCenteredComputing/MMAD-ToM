#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --signal=B:TERM@300
#SBATCH --job-name=imad_train
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
# Step 1: tests, then one debate-decision classifier per model (1,000 PubMedQA questions each). Output: classifier/<M|P|Q>/
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
start_job
"$PYI" tests/test_offline.py > "$TMPDIR/test_${SLURM_JOB_ID:-local}.log" 2>&1 || { tail -30 "$TMPDIR/test_${SLURM_JOB_ID:-local}.log"; echo "TESTS_FAILED"; exit 1; }
"$PYI" scripts/check_env.py || { echo "TESTS_FAILED"; exit 1; }
echo TESTS_PASSED
for a in M P Q; do
  load "$a" classifier/logs || exit 1
  step critique --url "$URL" --bench pubmedqa --agent "$a" --seed 0 --out classifier || { echo TRAIN_FAILED; exit 1; }
done
stop_server
for a in M P Q; do "$PYI" code/run.py train --agent "$a" || { echo TRAIN_FAILED; exit 1; }; done
echo "TRAIN_DONE $(date)"
