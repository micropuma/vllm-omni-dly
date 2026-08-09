# 01. Pipeline 拓扑

返回 [学习索引](README.md)。

先读 [pipeline.py](../../../vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py)。它是三个
stage 的静态拓扑，不包含具体模型算法。

## 需要读懂的三个声明

| Stage | `model_stage` | `execution_type` | 最终产物 |
|---|---|---|---|
| 0 | `llm` | `LLM_AR` | 文本和 latent |
| 1 | `tts` | `LLM_AR` | codec token |
| 2 | `code2wav` | `LLM_GENERATION` | 音频 |

在该文件中依次确认：

1. Stage 1 的 `input_sources=(0,)` 和 `custom_process_input_func=llm2tts`。
2. Stage 1 的异步下游函数是 `tts2code2wav_async_chunk`。
3. Stage 2 使用独立模型 `MiniCPMO45Code2Wav`，不是 Thinker/Talker 外壳的一个分支。
4. `final_output_type` 分别为 `text` 和 `audio`，因此 API 层会把两个 stage 的产物作为不同结果处理。

## 先建立的心智模型

`PipelineConfig` 决定模型边界，`deploy.yaml` 只决定这些边界如何部署到 GPU。

```text
pipeline.py: 结构不变
deploy.yaml : GPU、并发、KV cache、chunk 大小可变
```

下一步阅读 [02 Stage 边界与传输契约](02_stage_transfers.md)。
