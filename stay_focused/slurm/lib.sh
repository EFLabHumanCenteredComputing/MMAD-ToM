SERVER_PIDS=()

# Each job gets its own ports, so several jobs (e.g. seeds 0, 1, 2) can run on one node. 5 consecutive ports between
# 20000 and 32499 (below the range Linux hands out to outgoing connections), starting from a place that depends on the
# job id, each checked free. Sets PORT_MISTRAL, PORT_QWEN25, PORT_PHI, JUDGE_PORT, PORT_GRADER and PORTS.
pick_ports() {
    local base
    base=$(python - "${SLURM_JOB_ID:-0}" <<'PY'
import socket, sys
def free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False
first = (int(sys.argv[1]) % 2500) * 5
for i in range(2500):
    base = 20000 + (first + 5 * i) % 12500
    if all(free(base + k) for k in range(5)):
        print(base)
        break
PY
)
    base="${base%$'\r'}"
    [ -n "$base" ] || { echo "[error] no 5 free ports between 20000 and 32499" >&2; return 1; }
    export PORT_MISTRAL=$base PORT_QWEN25=$((base + 1)) PORT_PHI=$((base + 2)) JUDGE_PORT=$((base + 3)) PORT_GRADER=$((base + 4))
    export PORTS="mistral-7b=$PORT_MISTRAL,qwen2.5-7b=$PORT_QWEN25,phi-4-mini=$PORT_PHI"
    [ "${SEPARATE_JUDGE:-0}" = 1 ] && PORTS="$PORTS,$JUDGE_MODEL_NAME=$JUDGE_PORT"
    echo "ports: $PORTS, grader=$PORT_GRADER"
}

stop_servers() {
    for pid in "${SERVER_PIDS[@]}"; do
        kill "$pid" 2>/dev/null
    done
    wait 2>/dev/null
    SERVER_PIDS=()
}

start_server() {
    local name="$1" model="$2" port="$3" gib="$4"
    local util
    util=$(awk -v g="$gib" -v t="${GPU_TOTAL_GIB:-79.25}" 'BEGIN{printf "%.3f", g / t}')
    mkdir -p "$OUT_DIR/logs"
    local log="$OUT_DIR/logs/vllm_${name}_${SLURM_JOB_ID:-local}.log"
    vllm serve "$model" --served-model-name "$name" --port "$port" --host 127.0.0.1 \
        --gpu-memory-utilization "$util" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
        --dtype bfloat16 --enforce-eager > "$log" 2>&1 &
    SERVER_PIDS+=("$!")
    local pid="$!"
    for _ in $(seq 1 "${HEALTH_TRIES:-120}"); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "server $name died during startup, see $log" >&2
            return 1
        fi
        # The log line is written by the server of this job, so another job's server on this port is never taken for it.
        if grep -q "Application startup complete" "$log" && curl -sf "http://127.0.0.1:$port/health" > /dev/null; then
            return 0
        fi
        sleep "${HEALTH_POLL:-10}"
    done
    echo "server $name did not become healthy" >&2
    return 1
}

trap stop_servers EXIT
pick_ports || exit 1
