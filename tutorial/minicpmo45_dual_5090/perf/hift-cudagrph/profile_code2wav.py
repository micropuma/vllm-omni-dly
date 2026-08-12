#!/usr/bin/env python3
"""
Profile MiniCPM-o 4.5 code2wav (stage 1+2) with torch.profiler via Omni + ProfilerConfig.

Usage:
    python profile_code2wav.py \
        --deploy-config deploy-baseline.yaml \
        --trace-dir ./traces/baseline

    python profile_code2wav.py \
        --deploy-config deploy-hift.yaml \
        --trace-dir ./traces/hift

The script wraps Omni() with a ProfilerConfig so that ALL stage 1+2 activity on
GPU 1 is captured in a single chrome trace — no special HiFT instrumentation
needed.  The user locates the code2wav segment inside the trace by looking for
the ``_inference_pre_istft`` / ``istft`` boundary or by zooming into GPU 1.

Trace artifacts (per session) are written to:
    <trace_dir>/<timestamp>_<prefix>/
        trace_rank0.json
        ops.xlsx
        stacks_cpu.txt
        stacks_cuda.txt
"""

import argparse
import os
import time

from vllm.config.profiler import ProfilerConfig
from vllm_omni.entrypoints.omni import Omni

SEED = 42
MODEL = "/models/MiniCPM-o-4_5"
TRUST_REMOTE_CODE = True

# A simple text query that triggers TTS output (audio modality).
TTS_PROMPT = {
    "prompt": (
        "<|im_start|>system\n"
        "You are MiniCPM-o, a helpful multimodal assistant that can "
        "understand images, audio and video, and respond in text and speech."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Say hello, then introduce vLLM-Omni in one sentence."
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<|tts_bos|>"
    ),
    "modalities": ["text", "audio"],
}


def make_sampling_params(num_stages: int) -> list:
    """Return per-stage SamplingParams matching deploy.yaml defaults."""
    from vllm import SamplingParams

    thinker = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=2048,
        seed=SEED,
        detokenize=True,
        repetition_penalty=1.1,
    )
    talker = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_tokens=50,
        max_tokens=2048,
        stop_token_ids=[1],
        seed=SEED,
        detokenize=False,
    )
    code2wav = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=65536,
        seed=SEED,
        detokenize=True,
    )
    return [thinker, talker, code2wav][:num_stages]


def main():
    parser = argparse.ArgumentParser(
        description="Profile MiniCPM-o 4.5 code2wav with torch.profiler"
    )
    parser.add_argument(
        "--deploy-config",
        required=True,
        help="Path to deploy YAML (e.g. deploy-baseline.yaml or deploy-hift.yaml)",
    )
    parser.add_argument(
        "--trace-dir",
        required=True,
        help="Base directory for trace output (e.g. ./traces/baseline)",
    )
    parser.add_argument(
        "--model",
        default=MODEL,
        help=f"Model path or name (default: {MODEL})",
    )
    args = parser.parse_args()

    trace_dir = os.path.abspath(args.trace_dir)
    os.makedirs(trace_dir, exist_ok=True)
    print(f"Trace output directory: {trace_dir}")

    # ProfilerConfig — with_stack=True (default) provides Python call stacks
    # for every CUDA kernel in the chrome trace.
    profiler_config = ProfilerConfig(
        profiler="torch",
        torch_profiler_dir=trace_dir,
        torch_profiler_with_stack=True,
        torch_profiler_record_shapes=True,
    )

    print("=" * 60)
    print(f"  Deploy config: {args.deploy_config}")
    print(f"  Trace dir:     {trace_dir}")
    print(f"  Profiler:      {profiler_config.profiler}")
    print(f"  With stack:    {profiler_config.torch_profiler_with_stack}")
    print(f"  Record shapes: {profiler_config.torch_profiler_record_shapes}")
    print("=" * 60)

    omni = Omni(
        model=args.model,
        deploy_config=args.deploy_config,
        profiler_config=profiler_config,
        trust_remote_code=TRUST_REMOTE_CODE,
        stage_init_timeout=600,
    )

    sampling_params_list = make_sampling_params(omni.num_stages)
    print(f"Omni initialized with {omni.num_stages} stages.")

    # Warmup — run once without profiling to amortise JIT / CUDA init.
    print("\n[Warmup] Running one un-profiled generation...")
    omni.generate([TTS_PROMPT], sampling_params_list)
    print("[Warmup] Done.")

    # Profile — capture stage 1+2 (both run on GPU 1).
    print("\n[Profile] Starting torch profiler on stages [1, 2]...")
    omni.start_profile(stages=[1, 2])

    print("[Profile] Running one generation (stage 1+2 will be captured)...")
    omni.generate([TTS_PROMPT], sampling_params_list)

    print("[Profile] Stopping profiler...")
    omni.stop_profile(stages=[1, 2])

    # Give workers time to write trace files to disk.
    print("[Profile] Waiting 30s for workers to flush trace artifacts...")
    time.sleep(30)

    omni.close()
    print("\n[Profile] Done. Trace artifacts in: {}".format(trace_dir))


if __name__ == "__main__":
    main()
