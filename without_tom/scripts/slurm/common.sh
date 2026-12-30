# Shared helpers of the MMAD-ToM without Theory of Mind Slurm jobs (sourced by pilot.sbatch and run.sbatch).
# Two A100-80GB per job: GPU0 = the three reviewers together (memory fractions 0.27 / 0.27 /
# 0.20, --enforce-eager, bf16) or, while they are stopped, the CS1QA judge (Qwen3.5-9B); GPU1 = the area chair
# (Gemma-3-27B-IT, 0.92), up for the whole job. GSM8K, CommonsenseQA and MMLU-Pro compare the area chair's answers by
# code and are scored without a model, so they run in one pass. CS1QA needs the judge for the comparison (AC0c) and
# for scoring, so GPU0 switches: reviewers (S0, S1, AC0) -> judge (AC0c) -> reviewers (AC2 ... S5) -> judge (score).
# Only servers started by this job are ever stopped.

# ---- settings: config/cluster.env if present, else the defaults below
export MMAD_REPO="${MMAD_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRATCH="${SCRATCH:-$HOME/scratch}"
[ -f "$MMAD_REPO/config/cluster.env" ] && source "$MMAD_REPO/config/cluster.env"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
VENV_DIR="${VENV_DIR:-$SCRATCH/venvs/vllm}"
export TMPDIR="${MMAD_TMPDIR:-$SCRATCH/tmp/mmad}"
export MMAD_DATA_DIR="$MMAD_REPO/data"
export HF_HUB_OFFLINE=1                 # no downloads inside a job (see scripts/download_models.sh)
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_MAX_STOP_STRINGS=16         # the Phase 0 and solve calls send up to 7 stop strings (server setting only)
MMAD_CONCURRENCY="${MMAD_CONCURRENCY:-128}"
mkdir -p "$TMPDIR"
command -v module >/dev/null 2>&1 && module load python-v3.12
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" ]; then
  export CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-$SLURM_STEP_GPUS}"
fi
GPU0=$(echo "${CUDA_VISIBLE_DEVICES:?no GPU in this job}" | cut -d, -f1)
GPU1=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f2)
[ "$GPU0" != "$GPU1" ] || { echo "[error] this job needs 2 GPUs (got CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"; exit 1; }
# Ports: 5 consecutive ports below 32768 (Linux gives out ports from 32768 up to programs' outgoing connections, so a
# port there can be taken at random on a busy node), starting from a job-specific place, each checked free.
PORT=$(python3 - "${SLURM_JOB_ID:-0}" <<'PY'
import socket, sys
def free(p):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", p)); return True
    except OSError:
        return False
    finally:
        s.close()
first = (int(sys.argv[1]) % 2500) * 5
for i in range(2500):
    base = 20000 + (first + 5 * i) % 12500        # 20000-32499
    if all(free(base + k) for k in range(5)):
        print(base); break
PY
)
[ -n "$PORT" ] || { echo "[error] no 5 free ports found between 20000 and 32499"; exit 1; }
P_M=$PORT; P_P=$((PORT+1)); P_Q=$((PORT+2)); P_A=$((PORT+3)); P_J=$((PORT+4))
PIDS0=(); PIDS1=()                       # servers this job started on GPU0 (reviewers or judge) and GPU1 (area chair)

_stop() { if [ "$#" -gt 0 ]; then echo "[stop] $*"; kill "$@" 2>/dev/null || true; sleep 15; kill -9 "$@" 2>/dev/null || true; fi; }
stop_gpu0() { _stop "${PIDS0[@]}"; PIDS0=(); }                                    # reviewers or judge
stop_servers() { _stop "${PIDS0[@]}" "${PIDS1[@]}"; PIDS0=(); PIDS1=(); }        # everything of this job

serve() {   # serve <gpu> <model> <port> <mem_util> <max_len> <name> <log dir> [extra vLLM args]: start in background
  local gpu=$1 model=$2 port=$3 util=$4 maxlen=$5 name=$6 logdir=$7; shift 7
  local log="$logdir/server_${name}_${SLURM_JOB_ID:-local}.log"
  CUDA_VISIBLE_DEVICES=$gpu python3 -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name "$model" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --gpu-memory-utilization "$util" --max-model-len "$maxlen" "$@" > "$log" 2>&1 &
  local pid=$!
  if [ "$gpu" = "$GPU0" ]; then PIDS0+=($pid); else PIDS1+=($pid); fi
  echo "[serve] $name ($model) on GPU $gpu port $port max_len $maxlen pid $pid"
}

wait_ready() {   # wait_ready <port> <name> <log dir>: up to 30 min; stop at once if the server died
  local port=$1 name=$2 log="$3/server_$2_${SLURM_JOB_ID:-local}.log"
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; then echo "[ready] $name $(date +%T)"; return 0; fi
    if ! pgrep -f -- "--port $port" > /dev/null; then echo "[error] $name server died during startup"; tail -30 "$log"; return 1; fi
    sleep 10
  done
  echo "[error] $name not ready after 30 min"; tail -50 "$log"; return 1
}

start_reviewers() {   # GPU0: the three reviewers, one after the other
  serve "$GPU0" mistralai/Mistral-7B-Instruct-v0.3 $P_M 0.27 "$REVIEWER_MAXLEN" mistral "$1" --enforce-eager; wait_ready $P_M mistral "$1" || return 1
  serve "$GPU0" Qwen/Qwen2.5-7B-Instruct           $P_Q 0.27 "$REVIEWER_MAXLEN" qwen    "$1" --enforce-eager; wait_ready $P_Q qwen "$1" || return 1
  serve "$GPU0" microsoft/Phi-4-mini-instruct      $P_P 0.20 "$REVIEWER_MAXLEN" phi     "$1" --enforce-eager; wait_ready $P_P phi "$1" || return 1
}
start_area_chair() { serve "$GPU1" google/gemma-3-27b-it $P_A 0.92 "$AREA_CHAIR_MAXLEN" area_chair "$1"; }   # returns at once
start_judge() { serve "$GPU0" Qwen/Qwen3.5-9B $P_J 0.85 "$JUDGE_MAXLEN" judge "$1"; wait_ready $P_J judge "$1"; }

endpoints() {   # endpoints <file> <roles...>
  local f=$1; shift
  python3 - "$f" "$P_M" "$P_P" "$P_Q" "$P_A" "$P_J" "$@" <<'PY'
import json, sys
f, pm, pp, pq, pa, pj, *roles = sys.argv[1:]
ports = {"M": pm, "P": pp, "Q": pq, "area_chair": pa, "judge": pj}
json.dump({r: {"base_url": f"http://127.0.0.1:{ports[r]}/v1"} for r in roles}, open(f, "w"))
PY
}

check_resources() {
  nvidia-smi --id="$GPU0,$GPU1" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'
  local free; free=$(df -Pk "$TMPDIR" | awk 'NR==2 {print int($4/1048576)}')
  echo "[disk] free temporary space: ${free} GB"
  [ "$free" -ge 20 ] || { echo "[disk] not enough free space in $TMPDIR"; return 1; }
}

run_benchmark() {   # run_benchmark <benchmark> <out dir> [run.py options]: Phase 0 + R1-R5, then scoring (resumable)
  local bench=$1 out=$2; shift 2
  source "$MMAD_REPO/config/$bench.env"     # EXPECTED_N VALIDATION_IDS REVIEWER_MAXLEN AREA_CHAIR_MAXLEN JUDGE_MAXLEN
  local logdir="$out/logs"; mkdir -p "$logdir"
  python3 scripts/check_data.py "$bench" || return 1
  python3 scripts/check_models.py > /dev/null || { python3 scripts/check_models.py; return 1; }
  local ep="$out/endpoints_${SLURM_JOB_ID:-local}"
  local run="python3 code/$bench/run.py --out-dir $out --expect-n $EXPECTED_N --concurrency $MMAD_CONCURRENCY $*"
  endpoints "$ep.debate.json" M P Q area_chair
  endpoints "$ep.judge.json" area_chair judge
  start_area_chair "$logdir"             # GPU1, loads while the reviewers start on GPU0
  start_reviewers "$logdir" || return 1
  wait_ready $P_A area_chair "$logdir" || return 1
  if [ "$bench" != cs1qa ]; then
    # all stages, then exact-match scoring (no model); a second pass retries units that failed transiently
    $run --endpoints "$ep.debate.json" || $run --endpoints "$ep.debate.json" || return 1
  else
    local g1=S0,S1,AC0 g2=AC0c g3=AC2,S2,S3,AC4,S4,S5
    $run --endpoints "$ep.debate.json" --stages $g1 --no-score || $run --endpoints "$ep.debate.json" --stages $g1 --no-score || return 1
    stop_gpu0; start_judge "$logdir" || return 1
    $run --endpoints "$ep.judge.json" --stages $g2 --no-score || $run --endpoints "$ep.judge.json" --stages $g2 --no-score || return 1
    stop_gpu0; start_reviewers "$logdir" || return 1
    $run --endpoints "$ep.debate.json" --stages $g3 --no-score || $run --endpoints "$ep.debate.json" --stages $g3 --no-score || return 1
    stop_gpu0; start_judge "$logdir" || return 1
    # S5 is finished at this point, so this call only scores (with the judge)
    $run --endpoints "$ep.judge.json" --stages S5 || $run --endpoints "$ep.judge.json" --stages S5 || return 1
  fi
  stop_servers
}
