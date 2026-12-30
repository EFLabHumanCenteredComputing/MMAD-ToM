# Shared parts of the iMAD jobs (sourced by train, pilot and run). One GPU, one model at a time, bf16.
# Two Python environments: $VENV_DIR serves the model (vLLM), $IMAD_VENV runs the iMAD code.
# Only the server started by this job is ever stopped.
export IMAD_REPO="${IMAD_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRATCH="${SCRATCH:-$HOME/scratch}"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
VENV_DIR="${VENV_DIR:-$SCRATCH/venvs/vllm}"
IMAD_VENV="${IMAD_VENV:-$SCRATCH/venvs/imad}"
export TMPDIR="$SCRATCH/tmp/imad" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUTF8=1
THREADS="${THREADS:-64}"
mkdir -p "$TMPDIR"
command -v module >/dev/null 2>&1 && module load python-v3.12
PYV="$VENV_DIR/bin/python3"; PYI="$IMAD_VENV/bin/python"
[ -x "$PYV" ] || { echo "[error] no vLLM environment at $VENV_DIR"; exit 1; }
[ -x "$PYI" ] || { echo "[error] no iMAD environment at $IMAD_VENV; run: bash scripts/setup_env.sh"; exit 1; }
# on some clusters, jobs get their GPUs only in SLURM_JOB_GPUS
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" ]; then
  export CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-$SLURM_STEP_GPUS}"
fi
GPU=$(echo "${CUDA_VISIBLE_DEVICES:?no GPU in this job}" | cut -d, -f1)
# a free port for this job, 20000-32499, starting from a place given by the job number
PORT=$("$PYI" - "${SLURM_JOB_ID:-0}" <<'PY'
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
print(next((p for i in range(2500) if free(p := 20000 + (first + 5 * i) % 12500)), ""))
PY
)
[ -n "$PORT" ] || { echo "[error] no free port"; exit 1; }
URL="http://127.0.0.1:$PORT/v1"
declare -A HF_ID=( [M]=mistralai/Mistral-7B-Instruct-v0.3 [P]=microsoft/Phi-4-mini-instruct
                   [Q]=Qwen/Qwen2.5-7B-Instruct [judge]=Qwen/Qwen3.5-9B )
SERVER_PID=""

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true; sleep 15; kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

load() {   # load <M|P|Q|judge> <log dir>: serve this model on the job's GPU (stops the previous one)
  local role=$1 log="$2/server_$1_${SLURM_JOB_ID:-local}.log" maxlen=32768 util=0.90
  mkdir -p "$2"; stop_server
  [ "$role" = judge ] && { maxlen=16384; util=0.85; }
  CUDA_VISIBLE_DEVICES=$GPU PATH="$VENV_DIR/bin:$PATH" "$PYV" -m vllm.entrypoints.openai.api_server \
    --model "${HF_ID[$role]}" --served-model-name "${HF_ID[$role]}" --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 --gpu-memory-utilization "$util" --max-model-len "$maxlen" > "$log" 2>&1 &
  SERVER_PID=$!
  echo "[serve] ${HF_ID[$role]} on GPU $GPU port $PORT"
  for _ in $(seq 1 180); do      # up to 30 min; the server of this job must be alive and must serve this model
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "[error] $role server died during startup"; tail -30 "$log"; SERVER_PID=""; return 1; }
    if curl -sf "$URL/models" 2>/dev/null | grep -qF "${HF_ID[$role]}"; then echo "[ready] $role $(date +%T)"; return 0; fi
    sleep 10
  done
  echo "[error] $role not ready after 30 min"; tail -50 "$log"; stop_server; return 1
}

step() { "$PYI" code/run.py "$@" --threads "$THREADS" || "$PYI" code/run.py "$@" --threads "$THREADS"; }   # one retry; finished questions are skipped

start_job() {
  cd "$IMAD_REPO"
  trap stop_server EXIT
  trap 'echo "[signal] saved work is kept; submit the same command again to continue"; exit 143' TERM INT
  echo "Host $(hostname) | job ${SLURM_JOB_ID:-local} | GPU $GPU | start $(date)"
  nvidia-smi --id="$GPU" --query-gpu=name,memory.used,memory.total --format=csv,noheader
  "$PYV" -c "import vllm; print('vllm', vllm.__version__)" || exit 1
  "$PYV" scripts/check_models.py || exit 1
  local free; free=$(df -Pk "$TMPDIR" | awk 'NR==2 {print int($4/1048576)}')
  [ "$free" -ge 20 ] || { echo "[error] only ${free} GB free in $TMPDIR"; exit 1; }
}
