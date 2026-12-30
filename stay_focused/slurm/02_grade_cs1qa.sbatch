#!/bin/bash
#SBATCH --job-name=sf_grade_cs1qa
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out
# CS1QA has free-text answers: grade them with an LLM judge, once per condition.

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
source slurm/lib.sh

start_server judge "$GRADER_MODEL" "$PORT_GRADER" "$GIB_GRADER" || exit 1
for m in $MITIGATIONS; do
    python judge_cs1qa.py --debate-dir "$OUT_DIR/debate/$m" --ports "judge=$PORT_GRADER" --seed "$SEED" || exit 1
done
