#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --signal=B:TERM@300
# Full base-debate run of one benchmark (all questions x 3 reviewers x R0-R5) on 1 GPU.
# Submitted by submit_sequential.sh. Phase 0 (S0) is copied from the MMAD-ToM full run of the same benchmark
# and seed (S0_FROM, default ../mmad_tom/runs/full/seed<K>/<target>), so both conditions start from the same R0 answers.
# <target> is a benchmark: gsm8k, commonsenseqa, cs1qa (all questions) or mmlupro (the 373-question subset,
# config/mmlupro_sf373_indices.txt). SEED=0, 1 or 2 is required.
# (indices = dataset positions in data/mmlupro_test.json). Resubmitting resumes from the saved records.
# Output: runs/full/<target>/ for seed 0, runs/full/seed<K>/<target>/ for seeds 1 and 2 (records/, CHECK.md, analysis/REPORT.md + metrics.json, logs/)
set -uo pipefail
TARGET=$1; shift
case "${SEED:-}" in
  0) SUB="" ;;
  1|2) SUB="seed$SEED/" ;;
  *) echo "[error] set SEED=0, 1 or 2"; exit 1 ;;
esac
case "$TARGET" in
  mmlupro)      BENCH=mmlupro; IDS_FILE=config/mmlupro_sf373_indices.txt ;;
  gsm8k|commonsenseqa|cs1qa) BENCH=$TARGET; IDS_FILE="" ;;
  *) echo "[error] unknown target $TARGET"; exit 1 ;;
esac
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$MMAD_REPO"
trap 'stop_servers' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
OUT="$MMAD_REPO/runs/full/$SUB$TARGET"; mkdir -p "$OUT"
source "config/$BENCH.env"
S0_FROM="${S0_FROM:-$MMAD_REPO/../mmad_tom/runs/full/seed$SEED/$TARGET}"
[ -f "$S0_FROM/run_config.json" ] || { echo "[error] no MMAD-ToM run in $S0_FROM (needed for --reuse-s0)"; exit 1; }
SEL=(); CHK=(--expect-n "$EXPECTED_N")
if [ -n "$IDS_FILE" ]; then
  IDS=$(tr -d '[:space:]' < "$IDS_FILE"); echo "$IDS" > "$OUT/IDS.txt"
  SEL=(--ids "$IDS"); CHK=(--ids "$IDS")
fi

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPU $GPU0 | $TARGET | seed $SEED | S0 from $S0_FROM | start $(date)"
check_resources || exit 1
run_benchmark "$BENCH" "$OUT" "${SEL[@]}" --seed "$SEED" --reuse-s0 "$S0_FROM" "$@" || { echo "[run] incomplete; resubmit this benchmark to resume"; exit 1; }
python3 scripts/check_run.py "$OUT" "${CHK[@]}" || exit 1
python3 code/analyze.py "$OUT"
echo "finished $(date)"
