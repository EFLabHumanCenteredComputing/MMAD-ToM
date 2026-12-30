#!/bin/bash
#SBATCH --job-name=sf_pilot
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
# Small run of every condition in one job, then metrics and a readable report.
#   SEED=0 sbatch slurm/pilot.sbatch
#   SEED=0 LIMIT=10 DATASETS="gsm8k mmlupro" sbatch slurm/pilot.sbatch
# Output: outputs_pilot/

export LIMIT="${LIMIT:-5}"
export OUT_DIR="${OUT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/outputs_pilot}"
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
source slurm/lib.sh
case "$SEED" in 0|1|2) ;; *) echo "[error] set SEED, e.g.: SEED=0 sbatch slurm/pilot.sbatch"; exit 1 ;; esac

start_server mistral-7b mistralai/Mistral-7B-Instruct-v0.3 "$PORT_MISTRAL" "$GIB_MISTRAL" || exit 1
start_server qwen2.5-7b Qwen/Qwen2.5-7B-Instruct "$PORT_QWEN25" "$GIB_QWEN25" || exit 1
start_server phi-4-mini microsoft/Phi-4-mini-instruct "$PORT_PHI" "$GIB_PHI" || exit 1
if [ "$SEPARATE_JUDGE" = 1 ]; then   # DRIFTJudge / DRIFTPolicy on its own server (not the default)
    start_server "$JUDGE_MODEL_NAME" "$JUDGE_MODEL" "$JUDGE_PORT" "$GIB_JUDGE" || exit 1
fi
for m in $MITIGATIONS; do
    for ds in $DATASETS; do
        IDS=(); [ "$ds" = mmlupro ] && IDS=(--ids-file "$MMLUPRO_IDS")
        python run_debate.py --dataset "$ds" --mitigation "$m" --out "$OUT_DIR/debate" \
            --ports "$PORTS" --judge-model "$JUDGE_MODEL_NAME" \
            --rounds "$ROUNDS" --max-tokens "$MAX_TOKENS" --seed "$SEED" --concurrency "$LIMIT" --limit "$LIMIT" \
            ${IDS[@]+"${IDS[@]}"} || exit 1
    done
done
stop_servers

if [[ " $DATASETS " == *" cs1qa "* ]]; then
    start_server judge "$GRADER_MODEL" "$PORT_GRADER" "$GIB_GRADER" || exit 1
    for m in $MITIGATIONS; do
        python judge_cs1qa.py --debate-dir "$OUT_DIR/debate/$m" --ports "judge=$PORT_GRADER" --seed "$SEED" || exit 1
    done
    stop_servers
fi

python compute_metrics.py --debate-dir "$OUT_DIR/debate" --out "$OUT_DIR/metrics" --bootstrap 0
python show_debate.py --debate-dir "$OUT_DIR/debate" --mitigation $MITIGATIONS --dataset $DATASETS \
    --seed "$SEED" --limit "$LIMIT" --full > "$OUT_DIR/pilot_report.txt"
echo "report: $OUT_DIR/pilot_report.txt   metrics: $OUT_DIR/metrics/summary.md"
