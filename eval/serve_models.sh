#!/usr/bin/env bash
# ==============================================================================
# Manage vLLM OpenAI-compatible endpoints on a single 80GB GPU (e.g. A100/H100)
# Supports co-hosting all 3 Dense base models simultaneously (~68 GiB / 80 GiB)
# or switching to solo mode for 30B-A3B MoE / 32B OPD Teacher.
#
# Usage:
#   bash eval/serve_models.sh [start-dense|start-moe|start-teacher|status|stop]
# ==============================================================================
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/scratch/$USER/models}"
VENV_BIN="${VENV_BIN:-$(pwd)/.venv/bin}"
LOG_DIR="${LOG_DIR:-${MODEL_DIR}/logs}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
mkdir -p "${LOG_DIR}"

stop_all() {
  pkill -f "vllm serve ${MODEL_DIR}" 2>/dev/null || true
  for _ in {1..15}; do
    if ! pgrep -f "vllm serve ${MODEL_DIR}" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
}

launch_one() {
  local folder="$1"
  local served_name="$2"
  local port="$3"
  local mem_util="$4"
  local max_len="${5:-8192}"
  local log_file="${LOG_DIR}/${folder}_${port}.log"

  echo "[vLLM] Starting ${served_name} on 127.0.0.1:${port} (gpu_mem=${mem_util}, max_len=${max_len})..."
  nohup setsid "${VENV_BIN}/vllm" serve "${MODEL_DIR}/${folder}" \
    --served-model-name "${served_name}" \
    --host 127.0.0.1 \
    --port "${port}" \
    --dtype bfloat16 \
    --gpu-memory-utilization "${mem_util}" \
    --max-model-len "${max_len}" \
    --enforce-eager \
    > "${log_file}" 2>&1 < /dev/null &
}

wait_port() {
  local port="$1"
  local name="$2"
  for _ in {1..90}; do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[READY] ${name} -> http://127.0.0.1:${port}/v1"
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] Timeout waiting for ${name} on port ${port}. Tail of log:" >&2
  tail -n 30 "${LOG_DIR}"/*_"${port}".log >&2 || true
  return 1
}

show_status() {
  echo "=== GPU Memory Status ==="
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
  echo "=== Active vLLM Endpoints ==="
  for port in 8001 8002 8003 8004 8005; do
    if resp=$(curl -sf "http://127.0.0.1:${port}/v1/models" 2>/dev/null); then
      mdl=$("${VENV_BIN}/python" -c 'import sys,json; d=json.loads(sys.stdin.read()); print(d["data"][0]["id"])' <<< "$resp")
      echo "  [UP]   http://127.0.0.1:${port}/v1  ->  ${mdl}"
    else
      echo "  [DOWN] http://127.0.0.1:${port}/v1"
    fi
  done
}

CMD="${1:-status}"
case "${CMD}" in
  start-dense)
    stop_all
    launch_one "Qwen3-1.7B-Base" "Qwen/Qwen3-1.7B-Base" 8001 0.14 8192
    wait_port 8001 "Qwen/Qwen3-1.7B-Base"
    launch_one "Qwen3-8B-Base"   "Qwen/Qwen3-8B-Base"   8002 0.36 8192
    wait_port 8002 "Qwen/Qwen3-8B-Base"
    launch_one "Qwen2.5-7B"      "Qwen/Qwen2.5-7B"      8003 0.34 8192
    wait_port 8003 "Qwen/Qwen2.5-7B"
    show_status
    ;;
  start-moe)
    stop_all
    launch_one "Qwen3-30B-A3B-Base" "Qwen/Qwen3-30B-A3B-Base" 8004 0.90 8192
    wait_port 8004 "Qwen/Qwen3-30B-A3B-Base"
    show_status
    ;;
  start-teacher)
    stop_all
    launch_one "Qwen3-32B" "Qwen/Qwen3-32B" 8005 0.92 8192
    wait_port 8005 "Qwen/Qwen3-32B"
    show_status
    ;;
  stop)
    stop_all
    echo "[OK] Stopped all vLLM endpoints (GPU memory freed for training)."
    show_status
    ;;
  status)
    show_status
    ;;
  *)
    echo "Usage: $0 [start-dense|start-moe|start-teacher|status|stop]" >&2
    exit 1
    ;;
esac
