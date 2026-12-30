#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --signal=B:TERM@300
# Full MMAD-ToM without Theory of Mind run of one benchmark (all questions x 3 reviewers x R0-R5 + area chair) on 2 GPUs.
# Submitted by submit_sequential.sh. Phase 0 (S0) is copied from the MMAD-ToM full run of the same benchmark
# (S0_FROM, default ../mmad_tom/runs/full/seed0/<benchmark>), so both conditions start from the same R0 answers.
# MMLU-Pro: only the 373-question subset (config/mmlupro_sf373_indices.txt, dataset positions).
# Resubmitting resumes from the saved records (finished questions are skipped).
# Output: runs/full/<benchmark>/ (records/, CHECK.md, analysis/REPORT.md + metrics.json, logs/)
set -uo pipefail
BENCH=$1; shift
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$MMAD_REPO"
trap 'stop_servers' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
OUT="$MMAD_REPO/runs/full/$BENCH"; mkdir -p "$OUT"
source "config/$BENCH.env"
S0_FROM="${S0_FROM:-$MMAD_REPO/../mmad_tom/runs/full/seed0/$BENCH}"
[ -f "$S0_FROM/run_config.json" ] || { echo "[error] no MMAD-ToM run in $S0_FROM (needed for --reuse-s0)"; exit 1; }
SEL=(); CHK=(--expect-n "$EXPECTED_N")
if [ "$BENCH" = mmlupro ]; then
  IDS=$(tr -d '[:space:]' < config/mmlupro_sf373_indices.txt); echo "$IDS" > "$OUT/IDS.txt"
  SEL=(--ids "$IDS"); CHK=(--ids "$IDS")
fi

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPUs $GPU0,$GPU1 | $BENCH | S0 from $S0_FROM | start $(date)"
check_resources || exit 1
run_benchmark "$BENCH" "$OUT" "${SEL[@]}" --reuse-s0 "$S0_FROM" "$@" || { echo "[run] incomplete; resubmit this benchmark to resume"; exit 1; }
python3 scripts/check_run.py "$OUT" "${CHK[@]}" || exit 1
python3 code/analyze.py "$OUT"
echo "finished $(date)"
