#!/bin/bash
# Auto-generated benchmark runner — pkill-safe (name doesn't contain "vllm")
set -euo pipefail
cd /openbayes/home/workspace/vllm-omni-dly
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

LOGDIR="/openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/logs"
mkdir -p "$LOGDIR" "/openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/results"

echo "[$(date)] === Phase 1: BASELINE ===" 
echo "[$(date)] Starting server..."
bash /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/server-baseline.sh > "$LOGDIR/server_baseline.log" 2>&1 &
SRV=$!

echo "[$(date)] Waiting for health..."
for i in $(seq 1 120); do
  if curl -s http://127.0.0.1:8091/health > /dev/null 2>&1; then
    echo "[$(date)] Server ready (attempt $i)"
    break
  fi
  if ! kill -0 $SRV 2>/dev/null; then
    echo "[$(date)] SERVER DIED!"
    tail -50 "$LOGDIR/server_baseline.log"
    exit 1
  fi
  sleep 5
done

echo "[$(date)] Running benchmark..."
bash /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/bench.sh 8091 "/openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/results" 2>&1 || echo "[$(date)] BENCH WARNING: exit=$?"

echo "[$(date)] Stopping server..."
kill $SRV 2>/dev/null || true
wait $SRV 2>/dev/null || true
sleep 2
pkill -9 -f "vllm serve" 2>/dev/null || true
pkill -9 -f StageEngineCoreProc 2>/dev/null || true

echo "[$(date)] Waiting for GPU memory free..."
for i in $(seq 1 30); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1 | grep -oP '\d+')
  if [ -n "$USED" ] && [ "$USED" -lt 5000 ]; then
    echo "[$(date)] GPU memory freed ($USED MiB)"
    break
  fi
  sleep 3
done

echo "[$(date)] === Phase 2: HiFT ==="
echo "[$(date)] Starting server..."
bash /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/server-hift.sh > "$LOGDIR/server_hift.log" 2>&1 &
SRV=$!

echo "[$(date)] Waiting for health..."
for i in $(seq 1 120); do
  if curl -s http://127.0.0.1:8092/health > /dev/null 2>&1; then
    echo "[$(date)] Server ready (attempt $i)"
    break
  fi
  if ! kill -0 $SRV 2>/dev/null; then
    echo "[$(date)] SERVER DIED!"
    tail -50 "$LOGDIR/server_hift.log"
    exit 1
  fi
  sleep 5
done

echo "[$(date)] Running benchmark..."
bash /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/bench.sh 8092 "/openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/results" 2>&1 || echo "[$(date)] BENCH WARNING: exit=$?"

echo "[$(date)] Stopping server..."
kill $SRV 2>/dev/null || true
wait $SRV 2>/dev/null || true
sleep 2
pkill -9 -f "vllm serve" 2>/dev/null || true
pkill -9 -f StageEngineCoreProc 2>/dev/null || true

echo "[$(date)] === ALL DONE ==="
echo "Results: $(ls /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/results/ 2>/dev/null)"
