#!/usr/bin/env bash
# Run the full HiFT CUDA Graph A/B benchmark pipeline:
#   1. Start baseline server (port 8091) → bench → kill
#   2. Start HiFT server   (port 8092) → bench → kill
#
# The caller is responsible for sourcing the correct virtualenv and setting
# CUDA_VISIBLE_DEVICES before invoking this script.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

RESULTS_DIR="${SCRIPT_DIR}/results"
TRACES_DIR="${SCRIPT_DIR}/traces"
LOG_DIR="${SCRIPT_DIR}/logs"

mkdir -p "${RESULTS_DIR}" "${TRACES_DIR}" "${LOG_DIR}"

run_one() {
    local NAME="$1"
    local PORT="$2"
    local SERVER_SCRIPT="$3"

    echo ""
    echo "############################################################"
    echo "  Phase: ${NAME} (port ${PORT})"
    echo "############################################################"

    # Start server in background
    echo "[$(date '+%H:%M:%S')] Starting ${NAME} server on port ${PORT}..."
    bash "${SERVER_SCRIPT}" > "${LOG_DIR}/server_${NAME}.log" 2>&1 &
    SERVER_PID=$!

    # Wait for server to be ready
    echo "[$(date '+%H:%M:%S')] Waiting for server to be ready..."
    for i in $(seq 1 120); do
        if curl -s "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
            echo "[$(date '+%H:%M:%S')] Server ${NAME} is ready (attempt $i)."
            break
        fi
        if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] ERROR: Server ${NAME} died unexpectedly. Check ${LOG_DIR}/server_${NAME}.log"
            exit 1
        fi
        sleep 5
    done

    # Run benchmark
    echo "[$(date '+%H:%M:%S')] Running benchmark for ${NAME}..."
    bash "${SCRIPT_DIR}/bench.sh" "${PORT}" "${RESULTS_DIR}"

    # Stop server — kill entire process tree to free GPU memory
    echo "[$(date '+%H:%M:%S')] Stopping ${NAME} server..."
    # Kill the server parent
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    # Kill all child processes that may still hold GPU memory
    sleep 2
    pkill -9 -f "vllm serve" 2>/dev/null || true
    # Wait for GPU memory to actually free
    echo "[$(date '+%H:%M:%S')] Waiting for GPU memory release..."
    for i in $(seq 1 30); do
        USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1 | grep -oP '\d+')
        if [ -n "${USED}" ] && [ "${USED}" -lt 6000 ]; then
            echo "[$(date '+%H:%M:%S')] GPU memory freed (${USED} MiB)."
            break
        fi
        sleep 2
    done
    echo "[$(date '+%H:%M:%S')] ${NAME} phase complete."
}

# ---- Main ----

echo "============================================"
echo "  HiFT CUDA Graph A/B Benchmark Pipeline"
echo "  Baseline: port 8091 (HiFT graph OFF)"
echo "  HiFT:     port 8092 (HiFT graph ON)"
echo "============================================"

# Ensure clean state: kill any leftover vllm processes
echo "[$(date '+%H:%M:%S')] Cleaning up leftover processes..."
pkill -9 -f "vllm" 2>/dev/null || true
sleep 3
echo "[$(date '+%H:%M:%S')] Cleanup done."

# Phase 1: Baseline (HiFT graph disabled)
run_one "baseline" 8091 "${SCRIPT_DIR}/server-baseline.sh"

# Phase 2: HiFT (HiFT graph enabled)
run_one "hift" 8092 "${SCRIPT_DIR}/server-hift.sh"

echo ""
echo "============================================"
echo "  Pipeline complete."
echo "  Results: ${RESULTS_DIR}"
echo "  Server logs: ${LOG_DIR}"
echo "============================================"
