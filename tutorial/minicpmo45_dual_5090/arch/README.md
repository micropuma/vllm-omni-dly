# MiniCPM-o 4.5: 三 Stage 源码学习索引

本目录按数据流而不是按文件大小组织。目标是先明确每个 stage 的输入输出
契约，再进入模型实现和 vLLM-Omni 运行时。

```text
图片 / 音频 / 文本
        |
        v
Stage 0: Thinker (多模态 AR LLM)
        | text + TTS 对齐的 hidden states
        v
Stage 1: Talker (codec AR Transformer)
        | 离散 codec token delta
        v
Stage 2: Code2Wav (Flow/DiT + HiFT)
        | waveform
        v
      音频输出
```

## 推荐顺序

1. [01 Pipeline 拓扑](01_pipeline.md)
2. [02 Stage 边界与传输契约](02_stage_transfers.md)
3. [03 Stage 0: Thinker](03_stage0_thinker.md)
4. [04 Stage 1: Talker](04_stage1_talker.md)
5. [05 Stage 2: Code2Wav](05_stage2_code2wav.md)
6. [06 运行时与调试路径](06_runtime_debug.md)

## 学习时的边界模型

不要把三个 stage 当作一个端到端黑盒。先分别验证以下两个边界：

| 边界 | 生产者 | 消费者 | 最重要的数据 |
|---|---|---|---|
| `0 -> 1` | Thinker | Talker | `tts_token_ids` 和同长度的 `tts_hidden_states[N, 4096]` |
| `1 -> 2` | Talker | Code2Wav | `codes.audio`、`request_id`、`chunk_seq`、结束标志 |

最小学习目标是能分别构造这两个 payload，并解释每个字段为何存在。

## 配置入口

- 双 5090 教程部署：[deploy.yaml](../../../../tutorial/minicpmo45_dual_5090/deploy.yaml)
- 仓库默认双卡部署：[minicpmo_4_5_2gpu.yaml](../../../vllm_omni/deploy/minicpmo_4_5_2gpu.yaml)
- 离线端到端示例：[offline.py](../../../../tutorial/minicpmo45_dual_5090/offline/offline.py)
