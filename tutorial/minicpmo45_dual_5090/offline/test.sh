#!/usr/bin/env bash
# MiniCPM-o 4.5 离线推理一键测试：猫图 + 中文 → 中文文本 + 语音
#
# 前提：模型已下载到 /models/MiniCPM-o-4_5
#       cd /openbayes/home/workspace/vllm-omni-dly && source .venv/bin/activate
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTPUT_DIR="/openbayes/home/workspace/vllm-omni-dly/tutorial/logs"
CAT_IMG="/tmp/test_cat.jpg"

echo "══════════════════════════════════════════════"
echo "  MiniCPM-o 4.5 离线推理测试"
echo "  图片 + 中文 → 文本 + 语音 (双 RTX 5090)"
echo "══════════════════════════════════════════════"
echo ""

cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 1. 下载测试猫图
if [ ! -f "$CAT_IMG" ]; then
    echo "[1/3] 下载测试图片..."
    curl -sS -o "$CAT_IMG" "https://http.cat/200.jpg" || {
        echo "下载失败，回退到 vLLM 内置樱花图"
        CAT_IMG=""
    }
else
    echo "[1/3] 使用已有测试图片: $CAT_IMG"
fi

# 2. 准备输出目录
mkdir -p "$OUTPUT_DIR"
echo "[2/3] 输出目录: $OUTPUT_DIR"

# 3. 推理
echo "[3/3] 开始离线推理..."
echo ""

IMAGE_ARG=()
if [ -n "${CAT_IMG:-}" ] && [ -f "$CAT_IMG" ]; then
    IMAGE_ARG=(--image-path "$CAT_IMG")
fi

python "$SCRIPT_DIR/offline.py" \
    --model /models/MiniCPM-o-4_5 \
    --deploy-config "$SCRIPT_DIR/../deploy.yaml" \
    --query-type use_image \
    --modalities text,audio \
    --output-dir "$OUTPUT_DIR" \
    "${IMAGE_ARG[@]}"

echo ""
echo "══════════════════════════════════════════════"
echo "  测试完成。"
echo "  文本: $OUTPUT_DIR/*.txt"
echo "  语音: $OUTPUT_DIR/*.wav"
echo "══════════════════════════════════════════════"
