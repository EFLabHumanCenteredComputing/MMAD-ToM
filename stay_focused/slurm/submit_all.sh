#!/bin/bash
# Submit the full run of ONE seed: one array task per (mitigation, dataset, shard), then the CS1QA grader if needed.
#   SEED=0 bash slurm/submit_all.sh            # SEED=1 and SEED=2 can run at the same time (own ports and folders)
#   SEED=0 DATASETS="gsm8k commonsenseqa" bash slurm/submit_all.sh
#   AFTER_JOB=<job id> bash slurm/submit_all.sh       # queue behind a running job
#   PARALLEL=2 bash slurm/submit_all.sh               # array tasks at once (default 1)
set -e
cd "$(dirname "$(readlink -f "$0")")/.."
source slurm/env.sh
case "$SEED" in 0|1|2) ;; *) echo "[error] set SEED to 0, 1 or 2, e.g.: SEED=0 bash slurm/submit_all.sh"; exit 1 ;; esac
read -ra MIT_LIST <<< "$MITIGATIONS"
read -ra DS_LIST <<< "$DATASETS"
LAST=$(( ${#MIT_LIST[@]} * ${#DS_LIST[@]} * NUM_SHARDS - 1 ))
DEP=()
[ -n "$AFTER_JOB" ] && DEP=(--dependency=afterany:"$AFTER_JOB")

aid=$(sbatch --parsable "${DEP[@]}" --array=0-"$LAST"%"${PARALLEL:-1}" --export=ALL slurm/01_debate.sbatch)
echo "seed $SEED: debate array $aid: $((LAST + 1)) tasks = [$MITIGATIONS] x [$DATASETS] x $NUM_SHARDS shards"
if [[ " $DATASETS " == *" cs1qa "* ]]; then
    gid=$(sbatch --parsable --dependency=afterok:"$aid" --export=ALL slurm/02_grade_cs1qa.sbatch)
    echo "cs1qa grader job $gid"
fi
echo "when finished: python compute_metrics.py"
