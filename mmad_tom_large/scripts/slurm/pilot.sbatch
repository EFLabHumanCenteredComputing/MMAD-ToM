#!/bin/bash
#SBATCH --job-name=large_pilot
#SBATCH --partition=general
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=16:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --signal=B:TERM@300
# Pilot of MMAD-ToM with larger models, FOUR A100-80GB (all models bf16): 5 questions per
# benchmark (VALIDATION_IDS of config/<benchmark>.env) x 3 reviewers x R0-R5 with the area chair;
# every prompt logged (prompt_log/), then the check and the metrics of each benchmark.
# Submit from this folder:
#   sbatch scripts/slurm/pilot.sbatch
#   BENCHMARKS="gsm8k" sbatch scripts/slurm/pilot.sbatch        # only some benchmarks
# Output: runs/pilot/<benchmark>/ (records/, prompt_log/, CHECK.md, analysis/REPORT.md, logs/), summary runs/pilot/PILOT.md
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
cd "$MMAD_REPO"
trap 'stop_servers' EXIT
trap 'echo "[signal] TERM: saved records are kept; resubmit to resume"; exit 143' TERM INT
BENCHMARKS="${BENCHMARKS:-gsm8k commonsenseqa cs1qa mmlupro}"
OUT="$MMAD_REPO/runs/pilot"; mkdir -p "$OUT"
S0_FROM_ROOT="${S0_FROM_ROOT:-}"            # optional: copy Phase 0 from <S0_FROM_ROOT>/<benchmark> instead of generating it

echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPUs $GPUS | benchmarks: $BENCHMARKS | start $(date)"
python3 -c "import vllm; print('vllm', vllm.__version__)" || { echo "[error] vllm not importable"; exit 1; }
python3 scripts/check_models.py || { echo "[error] models missing from the cache; nothing was run"; exit 1; }
check_resources || exit 1

declare -A RESULT
for b in $BENCHMARKS; do
  source "config/$b.env"
  echo; echo "########## $b: questions $VALIDATION_IDS  $(date +%T)"
  if run_benchmark "$b" "$OUT/$b" --ids "$VALIDATION_IDS" --log-prompts ${S0_FROM_ROOT:+--reuse-s0 "$S0_FROM_ROOT/$b"}; then
    if python3 scripts/check_run.py "$OUT/$b" --ids "$VALIDATION_IDS"; then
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
  echo "# MMAD-ToM with larger models pilot (job ${SLURM_JOB_ID:-local}, $(date '+%F %T'))"; echo
  echo "| Benchmark | Questions | Result | Check | Metrics |"; echo "|---|---|---|---|---|"
  for b in $BENCHMARKS; do
    source "config/$b.env"
    echo "| $b | $VALIDATION_IDS | ${RESULT[$b]} | runs/pilot/$b/CHECK.md | runs/pilot/$b/analysis/REPORT.md |"
  done
} > "$OUT/PILOT.md"
cat "$OUT/PILOT.md"
echo "end $(date)"
