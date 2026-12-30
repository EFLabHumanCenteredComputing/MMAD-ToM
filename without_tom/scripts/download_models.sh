#!/bin/bash
# Download the five models (3 reviewers, area chair, judge) into HF_HOME. Run once on a LOGIN node (jobs run offline). Models that are
# already in the cache are only checked.
#   export HF_HOME=$SCRATCH/.cache/huggingface && bash scripts/download_models.sh
set -euo pipefail
: "${HF_HOME:?export HF_HOME first}"
export HF_HOME; unset HF_HUB_OFFLINE
for m in mistralai/Mistral-7B-Instruct-v0.3 microsoft/Phi-4-mini-instruct Qwen/Qwen2.5-7B-Instruct google/gemma-3-27b-it Qwen/Qwen3.5-9B; do
  echo "[download] $m"
  # whole repository: newer huggingface_hub treats a partial snapshot as incomplete when loading offline
  if command -v hf > /dev/null; then hf download "$m" > /dev/null; else huggingface-cli download "$m" > /dev/null; fi
done
python3 "$(dirname "$0")/check_models.py"
