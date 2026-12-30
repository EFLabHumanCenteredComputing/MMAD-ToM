#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --signal=B:TERM@300
# Full run of MMAD-ToM with larger models on one target (all questions x 3 reviewers x R0-R5 + area
# chair) on FOUR A100-80GB, all models bf16. Submitted by submit_sequential.sh. Phase 0 (S0) is generated
# here; S0_FROM=<run folder> copies it from another run with the same reviewers instead.
# <target> is a benchmark: gsm8k, commonsenseqa, cs1qa (all questions) or mmlupro (the 373-question subset,
# config/mmlupro_sf373_indices.txt). SEED=0, 1 or 2 is required.
# (indices = dataset positions in data/mmlupro_test.json). Resubmitting resumes from the saved records.
# Output: runs/full/seed<K>/<target>/ (records/, CHECK.md, analysis/REPORT.md + metrics.json, logs/)
set -uo pipefail
TARGET=$1; shift
case "${SEED:-}" in 0|1|2) ;; *) echo "[error] set SEED=0, 1 or 2"; exit 1 ;; esac
case "$TARGET" in
  mmlupro)      BENCH=mmlupro; IDS_FILE=config/mmlupro_sf373_indices.txt ;;
  gsm8k|commonsenseqa|cs1qa) BENCH=$TARGET; IDS_FILE="" ;;
  *) echo "[error] unknown target $TARGET"; exit 1 ;;
esac
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$MMAD_REPO"
trap 'stop_servers' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
OUT="$MMAD_REPO/runs/full/seed$SEED/$TARGET"; mkdir -p "$OUT"
source "config/$BENCH.env"
S0_FROM="${S0_FROM:-${S0_FROM_ROOT:+$S0_FROM_ROOT/$TARGET}}"     # S0_FROM_ROOT=<folder>: copy Phase 0 from <folder>/<target>
REUSE=()
if [ -n "${S0_FROM:-}" ]; then
  [ -f "$S0_FROM/run_config.json" ] || { echo "[error] S0_FROM=$S0_FROM is not a run folder"; exit 1; }
  REUSE=(--reuse-s0 "$S0_FROM")
fi
SEL=(); CHK=(--expect-n "$EXPECTED_N")
if [ -n "$IDS_FILE" ]; then
  IDS=$(tr -d '[:space:]' < "$IDS_FILE"); echo "$IDS" > "$OUT/IDS.txt"
  SEL=(--ids "$IDS"); CHK=(--ids "$IDS")
fi

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPUs $GPUS | $TARGET | seed $SEED | Phase 0 ${S0_FROM:+from $S0_FROM}${S0_FROM:-generated here} | start $(date)"
check_resources || exit 1
run_benchmark "$BENCH" "$OUT" "${SEL[@]}" --seed "$SEED" "${REUSE[@]}" "$@" || { echo "[run] incomplete; resubmit this target to resume"; exit 1; }
python3 scripts/check_run.py "$OUT" "${CHK[@]}" || exit 1
python3 code/analyze.py "$OUT"
echo "finished $(date)"
