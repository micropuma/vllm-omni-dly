#!/usr/bin/env bash
# Start vLLM-Omni server with HiFT CUDA Graph DISABLED (baseline).
# Port 8091.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve /models/MiniCPM-o-4_5 --omni \
    --served-model-name openbmb/MiniCPM-o-4_5 \
    --trust-remote-code \
    --deploy-config "${SCRIPT_DIR}/deploy-baseline.yaml" \
    --stage-init-timeout 600 \
    --host 0.0.0.0 --port 8091
