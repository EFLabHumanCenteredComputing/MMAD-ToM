#!/bin/bash
#SBATCH --job-name=sf_debate
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out
# One array task = one (mitigation, dataset, shard). submit_all.sh sets the --array range.

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
source slurm/lib.sh

read -ra MIT_LIST <<< "$MITIGATIONS"
read -ra DS_LIST <<< "$DATASETS"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
PER_MIT=$(( ${#DS_LIST[@]} * NUM_SHARDS ))
MIT="${MIT_LIST[$((TASK / PER_MIT))]}"
DS="${DS_LIST[$(( (TASK % PER_MIT) / NUM_SHARDS ))]}"
SHARD=$((TASK % NUM_SHARDS))
echo "task $TASK -> mitigation=$MIT dataset=$DS shard=$SHARD/$NUM_SHARDS seed=$SEED"
case "$SEED" in 0|1|2) ;; *) echo "[error] SEED must be 0, 1 or 2"; exit 1 ;; esac
IDS=(); [ "$DS" = mmlupro ] && IDS=(--ids-file "$MMLUPRO_IDS")

start_server mistral-7b mistralai/Mistral-7B-Instruct-v0.3 "$PORT_MISTRAL" "$GIB_MISTRAL" || exit 1
start_server qwen2.5-7b Qwen/Qwen2.5-7B-Instruct "$PORT_QWEN25" "$GIB_QWEN25" || exit 1
start_server phi-4-mini microsoft/Phi-4-mini-instruct "$PORT_PHI" "$GIB_PHI" || exit 1
if [ "$SEPARATE_JUDGE" = 1 ]; then   # DRIFTJudge / DRIFTPolicy on its own server (not the default)
    start_server "$JUDGE_MODEL_NAME" "$JUDGE_MODEL" "$JUDGE_PORT" "$GIB_JUDGE" || exit 1
fi

python run_debate.py --dataset "$DS" --mitigation "$MIT" --out "$OUT_DIR/debate" \
    --ports "$PORTS" --judge-model "$JUDGE_MODEL_NAME" \
    --rounds "$ROUNDS" --max-tokens "$MAX_TOKENS" --seed "$SEED" \
    --shard "$SHARD" --num-shards "$NUM_SHARDS" ${LIMIT:+--limit $LIMIT} ${IDS[@]+"${IDS[@]}"}
