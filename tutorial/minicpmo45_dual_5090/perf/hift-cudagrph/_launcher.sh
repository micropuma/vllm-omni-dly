#!/bin/bash
cd /openbayes/home/workspace/vllm-omni-dly
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
exec bash /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/perf/hift-cudagrph/run-all-benchmarks.sh
