#!/usr/bin/env bash
# Run torch.profiler capture for both baseline and HiFT deploy configs.
#
# Generates:
#   traces/baseline/<timestamp>_stage_1_stage_2/  (HiFT graph OFF)
#   traces/hift/<timestamp>_stage_1_stage_2/      (HiFT graph ON)
#
# Prerequisites (same as offline/test.sh):
#   cd /openbayes/home/workspace/vllm-omni-dly && source .venv/bin/activate
#   export CUDA_VISIBLE_DEVICES=0,1
#   export VLLM_WORKER_MULTIPROC_METHOD=spawn
set -euo pipefail

# Ensure required environment variables are set (idempotent).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")/../.."  # repo root

TRACES_DIR="${SCRIPT_DIR}/traces"

echo "============================================"
echo "  HiFT CUDA Graph torch.profiler Trace"
echo "============================================"

# --- Baseline ---
echo ""
echo "[1/2] Profiling BASELINE (HiFT graph OFF)..."
python "${SCRIPT_DIR}/profile_code2wav.py" \
    --deploy-config "${SCRIPT_DIR}/deploy-baseline.yaml" \
    --trace-dir "${TRACES_DIR}/baseline"

# --- HiFT ---
echo ""
echo "[2/2] Profiling HiFT (HiFT graph ON)..."
python "${SCRIPT_DIR}/profile_code2wav.py" \
    --deploy-config "${SCRIPT_DIR}/deploy-hift.yaml" \
    --trace-dir "${TRACES_DIR}/hift"

echo ""
echo "============================================"
echo "  Profiling complete."
echo "  Baseline trace: ${TRACES_DIR}/baseline/"
echo "  HiFT trace:     ${TRACES_DIR}/hift/"
echo "============================================"
