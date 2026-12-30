#!/bin/bash
#SBATCH --job-name=sf_personas
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out
# Generate the personas of every question (Qwen2-7B) into $PERSONA_DIR. Run it once, before the debates:
#   sbatch slurm/00_personas.sbatch

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
source slurm/lib.sh

start_server qwen2-7b Qwen/Qwen2-7B-Instruct "$PORT_GRADER" "${GIB_PERSONA:-32}" || exit 1
for d in $DATASETS; do
    python gen_personas.py --dataset "$d" --ports "qwen2-7b=$PORT_GRADER" || exit 1
done
