#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --signal=B:TERM@300
# Full MMAD-ToM run of one benchmark with one seed (all questions x 3 reviewers x R0-R5 + area chair)
# on 2 GPUs. Submitted by submit_sequential.sh, which passes SEED (0, 1 or 2).
# gsm8k, commonsenseqa, cs1qa: all questions. mmlupro: the 373-question subset (config/mmlupro_sf373_indices.txt,
# positions in data/mmlupro_test.json).
# Resubmitting resumes from the saved records (finished questions are skipped).
# Output: runs/full/seed<SEED>/<benchmark>/ (records/, CHECK.md, analysis/REPORT.md + metrics.json, logs/)
set -uo pipefail
BENCH=$1; shift
SEED="${SEED:?set SEED (0, 1 or 2), e.g. SEED=0 bash scripts/slurm/submit_sequential.sh}"
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$MMAD_REPO"
trap 'stop_servers' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
OUT="$MMAD_REPO/runs/full/seed$SEED/$BENCH"; mkdir -p "$OUT"
source "config/$BENCH.env"
SEL=(); CHK=(--expect-n "$EXPECTED_N")
if [ "$BENCH" = mmlupro ]; then
  IDS=$(tr -d '[:space:]' < config/mmlupro_sf373_indices.txt); echo "$IDS" > "$OUT/IDS.txt"
  SEL=(--ids "$IDS"); CHK=(--ids "$IDS")
fi

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPUs $GPU0,$GPU1 | $BENCH | seed $SEED | start $(date)"
python3 -c "import vllm; print('vllm', vllm.__version__)" || { echo "[error] vllm not importable"; exit 1; }
check_resources || exit 1
run_benchmark "$BENCH" "$OUT" --seed "$SEED" ${SEL[@]+"${SEL[@]}"} "$@" || { echo "[run] incomplete; resubmit this benchmark to resume"; exit 1; }
python3 scripts/check_run.py "$OUT" "${CHK[@]}" || exit 1
python3 code/analyze.py "$OUT"
echo "finished $(date)"
