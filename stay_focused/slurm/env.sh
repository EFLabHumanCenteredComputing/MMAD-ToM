# Settings shared by every job. Override any of them on the command line, e.g.
#   DATASETS="gsm8k mmlupro" MITIGATIONS="none policy" bash slurm/submit_all.sh
export SCRATCH="${SCRATCH:-$HOME/scratch}"
export PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PERSONA_DIR="${PERSONA_DIR:-$PROJECT_DIR/personas}"   # written by slurm/00_personas.sbatch
export VENV_DIR="${VENV_DIR:-$SCRATCH/venvs/vllm}"          # Python environment with vllm
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
export OUT_DIR="${OUT_DIR:-$PROJECT_DIR/outputs}"

# Experiment: rounds 0-5, 2048 tokens; temperature 0.3 / top_p 0.9 are run_debate.py defaults.
# The Stay-Focused baseline is DRIFTPolicy (DRIFTJudge detects drift, a feedback agent writes advice). Seeds 0, 1, 2.
export DATASETS="${DATASETS:-gsm8k commonsenseqa cs1qa mmlupro}"   # any of: gsm8k commonsenseqa mmlupro cs1qa
export MITIGATIONS="${MITIGATIONS:-policy}"
export MMLUPRO_IDS="${MMLUPRO_IDS:-$PROJECT_DIR/data/mmlupro_sf373_indices.txt}"   # MMLU-Pro: the 373-question subset
export ROUNDS="${ROUNDS:-5}"
export MAX_TOKENS="${MAX_TOKENS:-2048}"
export SEED="${SEED:-}"                                      # required: 0, 1 or 2 (checked by submit_all.sh / pilot.sbatch)
export NUM_SHARDS="${NUM_SHARDS:-4}"
# DRIFTJudge + DRIFTPolicy model. Default: Qwen2.5-7B, which is also served as debater Q,
# so no extra vLLM server is started. To use a separate model instead (started as a 4th server), e.g.:
#   JUDGE_MODEL_NAME=qwen2-7b JUDGE_MODEL=Qwen/Qwen2-7B-Instruct sbatch slurm/pilot.sbatch
export JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME:-qwen2.5-7b}"
export JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2-7B-Instruct}"    # only used when the judge is not a debater
# The server ports are chosen per job by pick_ports in lib.sh.
case " mistral-7b qwen2.5-7b phi-4-mini " in
    *" $JUDGE_MODEL_NAME "*) export SEPARATE_JUDGE=0 ;;
    *) export SEPARATE_JUDGE=1 ;;
esac

# vLLM
export PARTITION="${PARTITION:-general}"
# A prompt holds up to 5 full messages (previous round + earlier speakers of this round) + the current
# solution + feedback, and the reply: up to ~15k tokens with 2048-token messages, more for CS1QA programs.
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
export GIB_MISTRAL="${GIB_MISTRAL:-26}"   # Mistral needs the most cache memory per token (60 GiB in total on one 80 GB GPU)
export GIB_QWEN25="${GIB_QWEN25:-20}"
export GIB_PHI="${GIB_PHI:-14}"
export GIB_JUDGE="${GIB_JUDGE:-20}"        # only used for a separate judge server (then lower GIB_MISTRAL to 19: 73 GiB in total)

# CS1QA only: answers are graded after the debate by an LLM grader
export GRADER_MODEL="${GRADER_MODEL:-Qwen/Qwen3.5-9B}"
export GIB_GRADER="${GIB_GRADER:-32}"

command -v module >/dev/null 2>&1 && module load python-v3.12
[ -f "$VENV_DIR/bin/activate" ] && source "$VENV_DIR/bin/activate"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
[ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" ] && export CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-$SLURM_STEP_GPUS}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
cd "$PROJECT_DIR"
