#!/usr/bin/env bash
# Generic benchmark script for HiFT CUDA Graph A/B testing.
# Usage: ./bench.sh <PORT> [OUTPUT_DIR]
#
# PORT       — server port (e.g. 8091 for baseline, 8092 for HiFT).
# OUTPUT_DIR — where to write benchmark JSON results (default: ./results).
#
# Parameters mirror benchmark/tts-test.sh (seed-tts, 32 prompts, 3 warmup).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${1:?Usage: $0 <PORT> [OUTPUT_DIR]}"
OUTPUT_DIR="${2:-${SCRIPT_DIR}/results}"

mkdir -p "${OUTPUT_DIR}"

# WER eval requires whisper model download from HuggingFace — skipped
# in favor of latency-only metrics (itl_ms, audio_rtf, etc.).

RUN_ID="port${PORT}_$(date +%Y%m%d_%H%M%S)"
RESULT_FILE="${OUTPUT_DIR}/${RUN_ID}.json"

echo "============================================"
echo "  HiFT CUDA Graph Benchmark"
echo "  Port: ${PORT}"
echo "  Run ID: ${RUN_ID}"
echo "  Results: ${RESULT_FILE}"
echo "============================================"

vllm bench serve \
  --omni \
  --port "${PORT}" \
  --trust-remote-code \
  --max-concurrency 1 \
  --num-warmup 3 \
  --dataset-name seed-tts \
  --dataset-path /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/benchmark/datasets/tts/seedtts_testset \
  --num-prompts 32 \
  --no-oversample \
  --model /models/MiniCPM-o-4_5 \
  --served-model-name openbmb/MiniCPM-o-4_5 \
  --endpoint /v1/chat/completions \
  --backend openai-chat-omni \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf \
  --extra-body '{"modalities": ["text", "audio"], "chat_template_kwargs": {"enable_thinking": false, "use_tts_template": true}}' \
  --save-result \
  --result-dir "${OUTPUT_DIR}" \
  --result-filename "${RUN_ID}.json" 2>&1 | tee "${OUTPUT_DIR}/${RUN_ID}.log"

echo ""
echo "Benchmark complete. Results: ${RESULT_FILE}"
