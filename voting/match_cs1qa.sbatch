#!/bin/bash
#SBATCH --job-name=vote_cs1qa
#SBATCH --partition=general
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
# CS1QA vote: which answers mean the same (1 GPU, Qwen3.5-9B). Submit from this folder; the same command continues.
#   sbatch match_cs1qa.sbatch --limit 200     short test
#   sbatch match_cs1qa.sbatch                 everything
set -uo pipefail
SCRATCH="${SCRATCH:-$HOME/scratch}"
DATA="${DATA:-../mmad_tom/data/cs1qa_test_cleaned.jsonl}"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TMPDIR="$SCRATCH/tmp/vote"; mkdir -p "$TMPDIR"
command -v module >/dev/null 2>&1 && module load python-v3.12
source "${VENV_DIR:-$SCRATCH/venvs/vllm}/bin/activate"
[ -f "$DATA" ] || { echo "[error] no data file $DATA"; exit 1; }
PORT=$(python3 -c "import socket; s=[socket.socket() for _ in range(1)][0]; s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3.5-9B --served-model-name Qwen/Qwen3.5-9B --host 127.0.0.1 \
  --port "$PORT" --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 16384 > "server-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "[error] the model server stopped"; tail -30 "server-$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
python3 match_cs1qa.py --pairs cs1qa_pairs.jsonl --data "$DATA" --out cs1qa_labels.jsonl --url "http://127.0.0.1:$PORT/v1" "$@"
