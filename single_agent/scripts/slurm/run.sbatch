#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --signal=B:TERM@300
# Full single-agent run of one benchmark (all questions x 3 models x 6 stages R0-R5) on one GPU, for run seed SEED (0, 1 or 2;
# seed 0 lives in runs/full/<benchmark>/, seeds 1 and 2 in runs/full/seed<SEED>/<benchmark>/). Submit with submit_all.sh / submit_sequential.sh, or:
#   SEED=1 sbatch --export=ALL,SEED --job-name=sa_s1_gsm8k --time=12:00:00 --output=slurm-%x-%j.out scripts/slurm/run.sbatch gsm8k
# Resubmitting the same command resumes from the saved records (finished questions are skipped).
# Output: runs/full/<benchmark>/ or runs/full/seed<SEED>/<benchmark>/ (records/<model>/, CHECK.md, analysis/REPORT.md + metrics.json, logs/)
set -uo pipefail
BENCH=$1; shift
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$SA_REPO"
trap 'stop_server' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
case "${SEED:-}" in
  0) OUT="$SA_REPO/runs/full/$BENCH" ;;
  1|2) OUT="$SA_REPO/runs/full/seed$SEED/$BENCH" ;;
  *) echo "[error] set SEED to 0, 1 or 2"; exit 1 ;;
esac
mkdir -p "$OUT"
source "config/$BENCH.env"

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPU $GPU | $BENCH | seed $SEED | start $(date)"
check_resources || exit 1
# MMLU-Pro: only the 373-question subset (config/mmlupro_sf373_indices.txt, dataset positions).
SEL=(); CHK=(--expect-n "$EXPECTED_N")
if [ "$BENCH" = mmlupro ]; then
  IDS=$(tr -d '[:space:]' < config/mmlupro_sf373_indices.txt); echo "$IDS" > "$OUT/IDS.txt"
  SEL=(--ids "$IDS"); CHK=(--ids "$IDS")
fi
run_benchmark "$BENCH" "$OUT" --seed "$SEED" "${SEL[@]}" "$@" || { echo "[run] incomplete; resubmit the same command to resume"; exit 1; }
python3 scripts/check_run.py "$OUT" --benchmark "$BENCH" "${CHK[@]}" || exit 1
python3 code/analyze.py "$OUT"
echo "finished $(date)"
