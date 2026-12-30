# Shared helpers of the single-agent Slurm jobs (sourced by pilot.sbatch and run.sbatch).
# One GPU per job; ONE model is served at a time (Mistral-7B, then Phi-4-mini, then Qwen2.5-7B; for CS1QA then the
# judge), bf16. The models are independent (no peers), so the order does not change any output: every request has
# its own fixed seed. Only the server started by this job is ever stopped.

# ---- settings: config/cluster.env if present, else the defaults below
export SA_REPO="${SA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRATCH="${SCRATCH:-$HOME/scratch}"
[ -f "$SA_REPO/config/cluster.env" ] && source "$SA_REPO/config/cluster.env"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
VENV_DIR="${VENV_DIR:-$SCRATCH/venvs/vllm}"
export TMPDIR="${SA_TMPDIR:-$SCRATCH/tmp/single_agent}"
export HF_HUB_OFFLINE=1                 # no downloads inside a job (see scripts/download_models.sh)
export VLLM_USE_FLASHINFER_SAMPLER=0
SA_CONCURRENCY="${SA_CONCURRENCY:-64}"
mkdir -p "$TMPDIR"
command -v module >/dev/null 2>&1 && module load python-v3.12
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
# on some clusters, jobs get their GPUs only in SLURM_JOB_GPUS
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" ]; then
  export CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-$SLURM_STEP_GPUS}"
fi
GPU=$(echo "${CUDA_VISIBLE_DEVICES:?no GPU in this job}" | cut -d, -f1)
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

declare -A HF_ID=( [M]=mistralai/Mistral-7B-Instruct-v0.3 [P]=microsoft/Phi-4-mini-instruct
                   [Q]=Qwen/Qwen2.5-7B-Instruct [judge]=Qwen/Qwen3.5-9B )
SERVER_PID=""; LOADED=""

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    echo "[stop] $LOADED (pid $SERVER_PID)"; kill "$SERVER_PID" 2>/dev/null || true; sleep 15
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""; LOADED=""
}

load() {   # load <M|P|Q|judge> <max_len> <log dir>: serve this model on the job's GPU (stops the previous one)
  local role=$1 maxlen=$2 logdir=$3 util=0.90
  [ "$LOADED" = "$role" ] && return 0
  stop_server
  [ "$role" = judge ] && util=0.85
  local log="$logdir/server_${role}_${SLURM_JOB_ID:-local}.log"
  CUDA_VISIBLE_DEVICES=$GPU python3 -m vllm.entrypoints.openai.api_server \
    --model "${HF_ID[$role]}" --served-model-name "${HF_ID[$role]}" --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 --gpu-memory-utilization "$util" --max-model-len "$maxlen" > "$log" 2>&1 &
  SERVER_PID=$!
  echo "[serve] $role (${HF_ID[$role]}) on GPU $GPU port $PORT max_len $maxlen pid $SERVER_PID"
  for _ in $(seq 1 180); do      # up to 30 min; stop at once if the server died
    if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then echo "[ready] $role $(date +%T)"; LOADED=$role; return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "[error] $role server died during startup"; tail -30 "$log"; SERVER_PID=""; return 1; fi
    sleep 10
  done
  echo "[error] $role not ready after 30 min"; tail -50 "$log"; stop_server; return 1
}

check_resources() {
  nvidia-smi --id="$GPU" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'
  local free; free=$(df -Pk "$TMPDIR" | awk 'NR==2 {print int($4/1048576)}')
  echo "[disk] free temporary space: ${free} GB"
  [ "$free" -ge 20 ] || { echo "[disk] not enough free space in $TMPDIR"; return 1; }
}

run_benchmark() {   # run_benchmark <benchmark> <out dir> [run_single_agent.py options]: 3 models (+ judge), resumable
  local bench=$1 out=$2; shift 2
  source "$SA_REPO/config/$bench.env"            # EXPECTED_N VALIDATION_IDS MODEL_MAXLEN JUDGE_MAXLEN
  local logdir="$out/logs"; mkdir -p "$logdir"
  python3 scripts/check_data.py "$bench" || return 1
  python3 scripts/check_models.py > /dev/null || { python3 scripts/check_models.py; return 1; }
  local url="http://127.0.0.1:$PORT/v1" a
  for a in M P Q; do
    load "$a" "$MODEL_MAXLEN" "$logdir" || return 1
    # one retry pass: it resumes the questions that had an API error
    python3 code/run_single_agent.py --benchmark "$bench" --agent "$a" --base-url "$url" --out-dir "$out" \
        --concurrency "$SA_CONCURRENCY" "$@" \
      || python3 code/run_single_agent.py --benchmark "$bench" --agent "$a" --base-url "$url" --out-dir "$out" \
        --concurrency "$SA_CONCURRENCY" "$@" || return 1
  done
  if [ "$bench" = cs1qa ]; then
    load judge "$JUDGE_MAXLEN" "$logdir" || return 1
    python3 code/run_single_agent.py --benchmark cs1qa --score --judge-base-url "$url" --out-dir "$out" --concurrency "$SA_CONCURRENCY" \
      || python3 code/run_single_agent.py --benchmark cs1qa --score --judge-base-url "$url" --out-dir "$out" --concurrency "$SA_CONCURRENCY" \
      || return 1
  fi
  stop_server
}
