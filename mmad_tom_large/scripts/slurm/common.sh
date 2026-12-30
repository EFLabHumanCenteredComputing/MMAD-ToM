# Shared helpers of the Slurm jobs of MMAD-ToM with larger models (sourced by pilot.sbatch
# and run.sbatch). FOUR A100-80GB per job, every model bf16 (no quantization):
#   reviewers   Mistral-Small-24B-Instruct-2501 on GPU 1, phi-4 on GPU 2, Qwen2.5-32B-Instruct over GPUs 3-4 (tensor
#               parallel 2), all three at the same time
#   area chair  Llama-3.3-70B-Instruct over the 4 GPUs (tensor parallel 4, ~141 GB of weights), served from
#               AREA_CHAIR_DIR (downloaded without the original/ copy, scripts/download_models.sh); the reviewers are
#               stopped while it runs
#   judge       Qwen3.5-9B (CS1QA only): with the area chair for the answer comparisons of AC0c (Llama
#               AC_UTIL_WITH_JUDGE of each GPU + judge JUDGE_UTIL_WITH_AC of GPU 4), alone on GPU 1 for the scoring
# Order: reviewers: S0, S1 | area chair: AC0, AC0c, AC2 | reviewers: S2, S3 | area chair: AC4 | reviewers: S4, S5 |
#        scoring (CS1QA: judge; others: exact match, no model).
#        The layout does not change the requests: every request has its own seed, and
#        a stage starts only when the previous one is finished for every question and reviewer.
# Only servers started by this job are ever stopped.

# ---- settings: config/cluster.env if present, else the defaults below
export MMAD_REPO="${MMAD_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRATCH="${SCRATCH:-$HOME/scratch}"
[ -f "$MMAD_REPO/config/cluster.env" ] && source "$MMAD_REPO/config/cluster.env"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
export AREA_CHAIR_DIR="${AREA_CHAIR_DIR:-$SCRATCH/models/Llama-3.3-70B-Instruct}"
VENV_DIR="${VENV_DIR:-$SCRATCH/venvs/vllm}"
export TMPDIR="${MMAD_TMPDIR:-$SCRATCH/tmp/mmad}"
export MMAD_DATA_DIR="$MMAD_REPO/data"
export HF_HUB_OFFLINE=1                 # no downloads inside a job (see scripts/download_models.sh)
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_MAX_STOP_STRINGS=16         # the Phase 0 calls send up to 7 stop strings (server setting only)
MMAD_CONCURRENCY="${MMAD_CONCURRENCY:-128}"
REVIEWER_VLLM_ARGS="${REVIEWER_VLLM_ARGS:-}"   # extra vLLM arguments of the reviewer servers (serving speed only)
AC_ID=meta-llama/Llama-3.3-70B-Instruct  # the name the area chair is served under (= MODELS["area_chair"])
AC_UTIL_WITH_JUDGE="${AC_UTIL_WITH_JUDGE:-0.55}"   # CS1QA AC0c: Llama's share of each GPU when the judge runs beside it
JUDGE_UTIL_WITH_AC="${JUDGE_UTIL_WITH_AC:-0.38}"   # ... and the judge's share of GPU 4 (Llama 0.55 + judge 0.38 = 0.93)
mkdir -p "$TMPDIR"
command -v module >/dev/null 2>&1 && module load python-v3.12
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" ]; then
  export CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-$SLURM_STEP_GPUS}"
fi
IFS=, read -r G0 G1 G2 G3 _ <<< "${CUDA_VISIBLE_DEVICES:?no GPU in this job}"
[ -n "${G3:-}" ] || { echo "[error] this job needs 4 GPUs (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"; exit 1; }
GPUS="$G0,$G1,$G2,$G3"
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
PIDS0=(); LOADED=""                      # the servers this job started (process groups), and what they are
declare -A SERVER_PID                    # port -> pid of the server started on it

_stop() {   # stop the given servers with all their worker processes (each server is its own process group)
  [ "$#" -gt 0 ] || return 0
  echo "[stop] $*"
  local p; for p in "$@"; do kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true; done
  for _ in $(seq 1 12); do
    local alive=0; for p in "$@"; do pgrep -g "$p" > /dev/null 2>&1 && alive=1; done
    [ $alive = 0 ] && break; sleep 5
  done
  for p in "$@"; do kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true; done
  sleep 5
}
stop_servers() { _stop "${PIDS0[@]}"; PIDS0=(); LOADED=""; }

serve() {   # serve <gpus, comma-separated> <model path or id> <served name> <port> <mem_util> <max_len> <name> <log dir> [extra vLLM args]
  # one vLLM server, in the background, split over the given GPUs (tensor parallel = number of GPUs), bf16
  local gpus=$1 model=$2 served=$3 port=$4 util=$5 maxlen=$6 name=$7 logdir=$8; shift 8
  local tp; tp=$(echo "$gpus" | tr ',' '\n' | grep -c .)
  local log="$logdir/server_${name}_${SLURM_JOB_ID:-local}.log"
  CUDA_VISIBLE_DEVICES=$gpus setsid python3 -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name "$served" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --tensor-parallel-size "$tp" --gpu-memory-utilization "$util" --max-model-len "$maxlen" "$@" > "$log" 2>&1 &
  PIDS0+=($!); SERVER_PID[$port]=$!
  echo "[serve] $name ($served) on GPU(s) $gpus (tensor parallel $tp) port $port util $util max_len $maxlen pid $!"
}

wait_ready() {   # wait_ready <port> <name> <log dir>: up to 30 min; stop at once if the server died
  local port=$1 name=$2 log="$3/server_$2_${SLURM_JOB_ID:-local}.log" pid=${SERVER_PID[$1]:-}
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; then echo "[ready] $name $(date +%T)"; return 0; fi
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then echo "[error] $name server died during startup"; tail -30 "$log"; return 1; fi
    sleep 10
  done
  echo "[error] $name not ready after 30 min"; tail -50 "$log"; return 1
}

start_reviewers() {   # the three reviewers at the same time: Mistral-Small-24B on G0, phi-4 on G1, Qwen2.5-32B on G2+G3
  # shellcheck disable=SC2086
  serve "$G0" mistralai/Mistral-Small-24B-Instruct-2501 mistralai/Mistral-Small-24B-Instruct-2501 $P_M 0.90 "$REVIEWER_MAXLEN" mistral "$1" $REVIEWER_VLLM_ARGS
  # shellcheck disable=SC2086
  serve "$G1" microsoft/phi-4 microsoft/phi-4 $P_P 0.90 "$REVIEWER_MAXLEN" phi "$1" $REVIEWER_VLLM_ARGS
  # shellcheck disable=SC2086
  serve "$G2,$G3" Qwen/Qwen2.5-32B-Instruct Qwen/Qwen2.5-32B-Instruct $P_Q 0.90 "$REVIEWER_MAXLEN" qwen "$1" $REVIEWER_VLLM_ARGS
  wait_ready $P_M mistral "$1" && wait_ready $P_P phi "$1" && wait_ready $P_Q qwen "$1"
}

load() {   # load <reviewers|area_chair|area_chair+judge|judge> <log dir>: make this the running model(s) (no-op if already)
  local what=$1 logdir=$2
  [ "$LOADED" = "$what" ] && return 0
  stop_servers
  case $what in
    reviewers) start_reviewers "$logdir" || return 1 ;;
    area_chair)          # Llama-3.3-70B-Instruct, bf16 (no quantization), over the 4 GPUs
       serve "$GPUS" "$AREA_CHAIR_DIR" "$AC_ID" $P_A 0.90 "$AREA_CHAIR_MAXLEN" area_chair "$logdir"
       wait_ready $P_A area_chair "$logdir" || return 1 ;;
    area_chair+judge)    # CS1QA: the area chair first (less memory per GPU), then the judge on G3 in the memory left
       serve "$GPUS" "$AREA_CHAIR_DIR" "$AC_ID" $P_A "$AC_UTIL_WITH_JUDGE" "$AREA_CHAIR_MAXLEN" area_chair "$logdir"
       wait_ready $P_A area_chair "$logdir" || return 1
       serve "$G3" Qwen/Qwen3.5-9B Qwen/Qwen3.5-9B $P_J "$JUDGE_UTIL_WITH_AC" "$JUDGE_MAXLEN" judge "$logdir"
       wait_ready $P_J judge "$logdir" || return 1 ;;
    judge) serve "$G0" Qwen/Qwen3.5-9B Qwen/Qwen3.5-9B $P_J 0.85 "$JUDGE_MAXLEN" judge "$logdir"
       wait_ready $P_J judge "$logdir" || return 1 ;;
  esac
  LOADED=$what
}

endpoints() {   # endpoints <file> <roles...> (no roles: "{}")
  local f=$1; shift
  python3 - "$f" "$P_M" "$P_P" "$P_Q" "$P_A" "$P_J" "$@" <<'PY'
import json, sys
f, pm, pp, pq, pa, pj, *roles = sys.argv[1:]
ports = {"M": pm, "P": pp, "Q": pq, "area_chair": pa, "judge": pj}
json.dump({r: {"base_url": f"http://127.0.0.1:{ports[r]}/v1"} for r in roles}, open(f, "w"))
PY
}

check_resources() {
  nvidia-smi --id="$GPUS" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'
  local free; free=$(df -Pk "$TMPDIR" | awk 'NR==2 {print int($4/1048576)}')
  echo "[disk] free temporary space: ${free} GB"
  [ "$free" -ge 20 ] || { echo "[disk] not enough free space in $TMPDIR"; return 1; }
}

run_benchmark() {   # run_benchmark <benchmark> <out dir> [run.py options]: R0-R5 + scoring (resumable)
  local bench=$1 out=$2; shift 2
  source "$MMAD_REPO/config/$bench.env"     # EXPECTED_N VALIDATION_IDS REVIEWER_MAXLEN AREA_CHAIR_MAXLEN JUDGE_MAXLEN
  local logdir="$out/logs"; mkdir -p "$logdir"
  python3 scripts/check_data.py "$bench" || return 1
  python3 scripts/check_models.py > /dev/null || { python3 scripts/check_models.py; return 1; }
  local ep="$out/endpoints_${SLURM_JOB_ID:-local}"
  local run="python3 code/$bench/run.py --out-dir $out --expect-n $EXPECTED_N --concurrency $MMAD_CONCURRENCY $*"
  local r; for r in M P Q area_chair judge; do endpoints "$ep.$r.json" "$r"; done
  endpoints "$ep.reviewers.json" M P Q
  endpoints "$ep.area_chair+judge.json" area_chair judge
  endpoints "$ep.none.json"
  local ac=area_chair; [ "$bench" = cs1qa ] && ac=area_chair+judge   # CS1QA compares the area chair's answers with the judge

  step() {   # step <stages> <what to load>: load, run the stages (no scoring); one retry pass
    load "$2" "$logdir" || return 1
    echo "[step] $1 ($2) $(date +%T)"
    $run --endpoints "$ep.$2.json" --stages "$1" --no-score \
      || $run --endpoints "$ep.$2.json" --stages "$1" --no-score
  }
  case " $* " in
    *" --reuse-s0 "*) step S1 reviewers || return 1 ;;   # Phase 0 copied (the first call copies it)
    *) step S0,S1 reviewers || return 1 ;;
  esac
  step AC0,AC0c,AC2 "$ac" || return 1
  step S2,S3 reviewers || return 1
  step AC4 "$ac" || return 1
  step S4,S5 reviewers || return 1
  # scoring only (--stages none): CS1QA with the judge (reviewer answers and the area chair's solves); the others by exact match
  if [ "$bench" = cs1qa ]; then
    load judge "$logdir" || return 1
    $run --endpoints "$ep.judge.json" --stages none || $run --endpoints "$ep.judge.json" --stages none || return 1
  else
    stop_servers
    $run --endpoints "$ep.none.json" --stages none || $run --endpoints "$ep.none.json" --stages none || return 1
  fi
  stop_servers
}
