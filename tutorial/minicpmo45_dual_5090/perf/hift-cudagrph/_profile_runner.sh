#!/bin/bash
# Auto-generated profile runner
set -euo pipefail
cd /openbayes/home/workspace/vllm-omni-dly
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

LOGDIR="/openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/profile_logs"
mkdir -p "$LOGDIR"

echo "[$(date)] === Profile BASELINE ==="
python /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/profile_code2wav.py --deploy-config /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/deploy-baseline.yaml --trace-dir /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/traces/baseline 2>&1 | tee "$LOGDIR/profile_baseline.log"

echo "[$(date)] === Profile HiFT ==="
python /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/profile_code2wav.py --deploy-config /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/deploy-hift.yaml --trace-dir /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/traces/hift 2>&1 | tee "$LOGDIR/profile_hift.log"

echo "[$(date)] === PROFILE ALL DONE ==="
echo "Traces: $(find /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/traces/ -name trace_rank0.json 2>/dev/null)"
