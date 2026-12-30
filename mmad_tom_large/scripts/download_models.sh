#!/bin/bash
# Download the five models on a LOGIN node (jobs run offline):
#   - the 3 larger reviewers and the CS1QA judge into HF_HOME
#   - the area chair, meta-llama/Llama-3.3-70B-Instruct (~141 GB, bf16), into AREA_CHAIR_DIR, WITHOUT its original/
#     folder (a second copy of the weights in Meta's format, ~141 GB, which vLLM does not use).
# Llama 3.3 is gated: first accept its licence on https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct with the
# account of your token (hf auth login), and wait for the approval e-mail.
#   export HF_HOME=$SCRATCH/.cache/huggingface && bash scripts/download_models.sh
set -euo pipefail
: "${HF_HOME:?export HF_HOME first}"
export HF_HOME; unset HF_HUB_OFFLINE
AREA_CHAIR_DIR="${AREA_CHAIR_DIR:-$SCRATCH/models/Llama-3.3-70B-Instruct}"
command -v hf > /dev/null || { echo "[error] the hf command is missing (activate the venv)"; exit 1; }
for m in mistralai/Mistral-Small-24B-Instruct-2501 microsoft/phi-4 Qwen/Qwen2.5-32B-Instruct Qwen/Qwen3.5-9B; do
  echo "[download] $m"
  # whole repository: newer huggingface_hub treats a partial snapshot as incomplete when loading offline
  hf download "$m" > /dev/null
done
echo "[download] meta-llama/Llama-3.3-70B-Instruct -> $AREA_CHAIR_DIR (without original/)"
mkdir -p "$AREA_CHAIR_DIR"
hf download meta-llama/Llama-3.3-70B-Instruct --exclude "original/*" --local-dir "$AREA_CHAIR_DIR"
AREA_CHAIR_DIR="$AREA_CHAIR_DIR" python3 "$(dirname "$0")/check_models.py"
