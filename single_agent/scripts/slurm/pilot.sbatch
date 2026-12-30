#!/bin/bash
#SBATCH --job-name=sa_pilot
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --signal=B:TERM@300
# Pilot: 5 questions per benchmark (VALIDATION_IDS of config/<benchmark>.env) x 3 models x 6 stages (R0-R5), every prompt
# stored in the records, then the check and the metrics of each benchmark. Submit from this folder:
#   sbatch scripts/slurm/pilot.sbatch
#   BENCHMARKS="gsm8k" sbatch scripts/slurm/pilot.sbatch        # only some benchmarks
# Output: runs/pilot/<benchmark>/ (records/<model>/, CHECK.md, analysis/REPORT.md, logs/), summary runs/pilot/PILOT.md
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$SA_REPO"
trap 'stop_server' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
BENCHMARKS="${BENCHMARKS:-gsm8k commonsenseqa cs1qa mmlupro}"
OUT="$SA_REPO/runs/pilot"; mkdir -p "$OUT"

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPU $GPU | benchmarks: $BENCHMARKS | start $(date)"
python3 -c "import vllm; print('vllm', vllm.__version__)" || { echo "[error] vllm not importable"; exit 1; }
python3 scripts/check_models.py || { echo "[error] models missing from the cache; nothing was run"; exit 1; }
check_resources || exit 1

declare -A RESULT
for b in $BENCHMARKS; do
  source "config/$b.env"
  echo; echo "########## $b: questions $VALIDATION_IDS  $(date +%T)"
  if run_benchmark "$b" "$OUT/$b" --ids "$VALIDATION_IDS" --log-prompts; then
    if python3 scripts/check_run.py "$OUT/$b" --benchmark "$b" --ids "$VALIDATION_IDS"; then
      python3 code/analyze.py "$OUT/$b" > /dev/null && RESULT[$b]="PASSED" || RESULT[$b]="PASSED (metrics failed)"
    else
      RESULT[$b]="FAILED checks: $(cat "$OUT/$b/CHECK_FAILED")"
    fi
  else
    RESULT[$b]="INCOMPLETE (see $OUT/$b/logs/)"
  fi
  echo "########## $b: ${RESULT[$b]}  $(date +%T)"
done

{
  echo "# Single-agent pilot (job ${SLURM_JOB_ID:-local}, $(date '+%F %T'))"; echo
  echo "| Benchmark | Questions | Result | Check | Metrics |"; echo "|---|---|---|---|---|"
  for b in $BENCHMARKS; do
    source "config/$b.env"
    echo "| $b | $VALIDATION_IDS | ${RESULT[$b]} | runs/pilot/$b/CHECK.md | runs/pilot/$b/analysis/REPORT.md |"
  done
} > "$OUT/PILOT.md"
cat "$OUT/PILOT.md"
echo "end $(date)"
