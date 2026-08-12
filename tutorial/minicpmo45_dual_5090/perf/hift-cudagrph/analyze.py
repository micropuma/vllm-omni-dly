#!/usr/bin/env python3
"""
Analyze and compare HiFT CUDA Graph benchmark results and torch.profiler traces.

Usage:
    python analyze.py [--results-dir ./results] [--traces-dir ./traces]

Finds:
    - Benchmark JSON files for baseline (port 8091) and HiFT (port 8092).
    - Chrome trace JSON files under traces/baseline/ and traces/hift/.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def find_result_json(results_dir: str, name: str) -> Path | None:
    """Find the most recent benchmark JSON for *name* (e.g. 'port8091')."""
    candidates = sorted(
        Path(results_dir).glob(f"bench_{name}_*.json"),
        key=os.path.getmtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def find_trace_json(traces_dir: str, variant: str) -> Path | None:
    """Find trace_rank0.json under traces/<variant>/<session>/."""
    base = Path(traces_dir) / variant
    if not base.is_dir():
        return None
    for session_dir in sorted(base.iterdir(), reverse=True):
        trace = session_dir / "trace_rank0.json"
        if trace.exists():
            return trace
    return None


def load_bench_metrics(json_path: Path) -> dict:
    """Load benchmark JSON and extract key percentile metrics."""
    with open(json_path) as f:
        data = json.load(f)

    metrics = {}
    # vllm bench serve outputs vary; try common structures.
    if isinstance(data, dict):
        for key in ("itl_ms", "audio_rtf", "ttft_ms", "tpot_ms", "e2el_ms", "audio_ttfp_ms"):
            if key in data:
                val = data[key]
                if isinstance(val, dict):
                    for pct, v in val.items():
                        metrics[f"{key}_{pct}"] = v
                else:
                    metrics[key] = val
        # Also try nested "results" key
        if "results" in data and isinstance(data["results"], dict):
            for k, v in data["results"].items():
                if isinstance(v, dict):
                    for pct, pv in v.items():
                        metrics[f"{k}_{pct}"] = pv
                else:
                    metrics[k] = v
    return metrics


def find_kernels_in_trace(trace_path: Path, patterns: list[str]) -> dict[str, list[dict]]:
    """Search chrome trace JSON for GPU kernel events whose name contains any pattern.

    Returns dict mapping pattern -> list of matching events (each with dur, name, cat).
    """
    with open(trace_path) as f:
        trace = json.load(f)

    events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace

    results: dict[str, list[dict]] = {p: [] for p in patterns}
    for evt in events:
        name = evt.get("name", "")
        cat = evt.get("cat", "")
        # Only consider GPU kernel events
        if cat not in ("kernel", "gpu_kernel", "cuda"):
            continue
        for pat in patterns:
            if pat.lower() in name.lower():
                results[pat].append(
                    {
                        "name": name,
                        "dur_us": evt.get("dur", 0),
                        "cat": cat,
                    }
                )
    return results


def summarize_kernels(kernel_results: dict[str, list[dict]]) -> dict:
    """Produce total duration per pattern."""
    summary = {}
    for pat, events in kernel_results.items():
        if not events:
            summary[pat] = {"count": 0, "total_dur_us": 0}
        else:
            durs = [e["dur_us"] for e in events]
            summary[pat] = {
                "count": len(events),
                "total_dur_us": sum(durs),
                "mean_dur_us": sum(durs) / len(durs),
                "min_dur_us": min(durs),
                "max_dur_us": max(durs),
            }
    return summary


def fmt_delta(baseline: float, hift: float) -> str:
    """Format relative delta: negative = speedup, positive = regression."""
    if baseline == 0:
        return "N/A"
    delta = (hift - baseline) / baseline * 100
    sign = "-" if delta < 0 else "+"
    return f"{sign}{abs(delta):.1f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Compare HiFT CUDA Graph benchmark & trace results"
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Path to benchmark results directory",
    )
    parser.add_argument(
        "--traces-dir",
        default=None,
        help="Path to torch.profiler traces directory",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    results_dir = args.results_dir or str(script_dir / "results")
    traces_dir = args.traces_dir or str(script_dir / "traces")

    print("=" * 70)
    print("  HiFT CUDA Graph — A/B Analysis")
    print("=" * 70)

    # ---- Part 1: Benchmark metrics ----
    print("\n" + "-" * 50)
    print("  Part 1: Benchmark Metrics (vllm bench serve)")
    print("-" * 50)

    baseline_json = find_result_json(results_dir, "port8091")
    hift_json = find_result_json(results_dir, "port8092")

    if baseline_json and hift_json:
        baseline_metrics = load_bench_metrics(baseline_json)
        hift_metrics = load_bench_metrics(hift_json)

        print(f"\n  Baseline JSON: {baseline_json.name}")
        print(f"  HiFT JSON:     {hift_json.name}\n")

        all_keys = sorted(set(baseline_metrics.keys()) | set(hift_metrics.keys()))
        # Show key TTS metrics first
        priority = [k for k in all_keys if "audio" in k.lower() or "itl" in k.lower() or "rtf" in k.lower()]
        other = [k for k in all_keys if k not in priority]

        print(f"  {'Metric':<35s} {'Baseline':>12s} {'HiFT':>12s} {'Delta':>10s}")
        print(f"  {'-'*35} {'-'*12} {'-'*12} {'-'*10}")

        for key in priority + other:
            b = baseline_metrics.get(key)
            h = hift_metrics.get(key)
            b_str = f"{b:.4f}" if isinstance(b, (int, float)) else str(b)[:11]
            h_str = f"{h:.4f}" if isinstance(h, (int, float)) else str(h)[:11]
            delta = ""
            if isinstance(b, (int, float)) and isinstance(h, (int, float)):
                delta = fmt_delta(b, h)
            print(f"  {key:<35s} {b_str:>12s} {h_str:>12s} {delta:>10s}")
    else:
        missing = []
        if not baseline_json:
            missing.append("baseline (port8091)")
        if not hift_json:
            missing.append("hift (port8092)")
        print(f"\n  [SKIP] Benchmark JSON not found: {', '.join(missing)}")
        print(f"  (Looked in {results_dir})")

    # ---- Part 2: Trace kernel analysis ----
    print("\n" + "-" * 50)
    print("  Part 2: Trace Kernel Timing (chrome trace)")
    print("-" * 50)

    baseline_trace = find_trace_json(traces_dir, "baseline")
    hift_trace = find_trace_json(traces_dir, "hift")

    # Key kernel patterns to look for (HiFT vocoder related)
    kernel_patterns = [
        "istft",
        "pre_istft",
        "HiFT",
        "vocoder",
        "upsample",
        "fade_in_out",
    ]

    if baseline_trace and hift_trace:
        print(f"\n  Baseline trace: {baseline_trace}")
        print(f"  HiFT trace:     {hift_trace}\n")

        baseline_kernels = find_kernels_in_trace(baseline_trace, kernel_patterns)
        hift_kernels = find_kernels_in_trace(hift_trace, kernel_patterns)

        baseline_summary = summarize_kernels(baseline_kernels)
        hift_summary = summarize_kernels(hift_kernels)

        print(f"  {'Pattern':<25s} {'Count(B)':>8s} {'Total_us(B)':>12s} {'Count(H)':>8s} {'Total_us(H)':>12s} {'Delta':>10s}")
        print(f"  {'-'*25} {'-'*8} {'-'*12} {'-'*8} {'-'*12} {'-'*10}")

        for pat in kernel_patterns:
            bs = baseline_summary.get(pat, {})
            hs = hift_summary.get(pat, {})
            b_count = bs.get("count", 0)
            b_total = bs.get("total_dur_us", 0)
            h_count = hs.get("count", 0)
            h_total = hs.get("total_dur_us", 0)
            delta = fmt_delta(b_total, h_total) if b_total > 0 or h_total > 0 else ""
            print(f"  {pat:<25s} {b_count:>8d} {b_total:>12.1f} {h_count:>8d} {h_total:>12.1f} {delta:>10s}")
    else:
        missing = []
        if not baseline_trace:
            missing.append("baseline")
        if not hift_trace:
            missing.append("hift")
        print(f"\n  [SKIP] Trace JSON not found: {', '.join(missing)}")
        print(f"  (Looked in {traces_dir}/baseline/ and {traces_dir}/hift/)")
        print(f"  Run 'bash run-profile.sh' first to generate traces.")

    print("\n" + "=" * 70)
    print("  Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
