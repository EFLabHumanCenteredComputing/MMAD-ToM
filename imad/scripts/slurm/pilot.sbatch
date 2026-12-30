#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --signal=B:TERM@300
#SBATCH --job-name=imad_pilot
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
# Step 2: 20 questions of each dataset, all debated to test the debate code. Not results. Output: runs/pilot/<dataset>/
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/slurm/common.sh"
start_job
opts() { echo "--bench $1 --seed 0 --out runs/pilot/$1 --limit 20 --all $([ "$1" = mmlupro ] && echo "--ids sf373")"; }
for a in M P Q; do
  load "$a" runs/pilot/logs || exit 1
  for b in gsm8k commonsenseqa cs1qa mmlupro; do
    for s in critique gate debate; do step "$s" --agent "$a" --url "$URL" $(opts "$b") || echo "[error] $s $a $b"; done
  done
done
load judge runs/pilot/logs && step grade --url "$URL" $(opts cs1qa) || echo "[error] grade"
stop_server
for b in gsm8k commonsenseqa cs1qa mmlupro; do echo; "$PYI" code/analyze.py "runs/pilot/$b"; done
echo "PILOT_END $(date)"
