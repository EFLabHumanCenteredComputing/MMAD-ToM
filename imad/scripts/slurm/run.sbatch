#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --signal=B:TERM@300
# Step 3: one dataset, one seed, all three models. Submit with submit_seed.sh. Output: runs/full/seed<SEED>/<dataset>/
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
b=$1; case "${SEED:-}" in 0|1|2) ;; *) echo "[error] set SEED to 0, 1 or 2"; exit 1 ;; esac
start_job
out="runs/full/seed$SEED/$b"; ids=(); [ "$b" = mmlupro ] && ids=(--ids sf373)
for a in M P Q; do
  load "$a" "$out/logs" || exit 1
  for s in critique gate debate; do
    step "$s" --agent "$a" --url "$URL" --bench "$b" --seed "$SEED" --out "$out" "${ids[@]}" || { echo "RUN_INCOMPLETE ($s $a); submit again to continue"; exit 1; }
  done
done
if [ "$b" = cs1qa ]; then
  load judge "$out/logs" || exit 1
  step grade --url "$URL" --bench "$b" --seed "$SEED" --out "$out" || { echo "RUN_INCOMPLETE (grade); submit again to continue"; exit 1; }
fi
stop_server
"$PYI" code/analyze.py "$out"; code=$?
echo "RUN_END $(date)"; exit $code
