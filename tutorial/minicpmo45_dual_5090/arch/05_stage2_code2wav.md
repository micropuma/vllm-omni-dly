# 05. Stage 2: Code2Wav

返回 [学习索引](README.md)。建议按三层阅读：

1. [minicpmo_4_5_code2wav.py](../../../vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_code2wav.py)：Stage 2 请求与生命周期。
2. [batched_token2wav.py](../../../vllm_omni/model_executor/models/minicpmo_4_5/batched_token2wav.py)：同 shape batch 和 request-local cache。
3. [step_audio2_token2wav.py](../../../vllm_omni/model_executor/models/step_audio2/step_audio2_token2wav.py)：实际 Token2Wav 模型。

## 它不是 LLM

```text
codec ids
  -> S3 tokenizer / speech features
  -> Flow encoder
  -> conditional flow matching + DiT estimator
  -> mel spectrogram
  -> HiFT vocoder
  -> waveform
```

`MiniCPMO45Code2Wav` 以 request ID 保存 `_RequestState`，底层 `BatchedToken2WavState` 保存：

```text
flow_cache: Flow/DiT 流式状态
hift_cache: HiFT overlap-add 状态
```

这些是普通 PyTorch 张量状态，不是 vLLM paged KV cache。Stage 2 的 `max_model_len=65536`
是调度边界，不能用它估算 KV 显存。

## 流式 state

默认实现会裁剪历史：保留有限的 mel、waveform overlap 和 DiT attention cache 窗口。相关常量见
[step_audio2_constants.py](../../../vllm_omni/model_executor/models/step_audio2/step_audio2_constants.py)。

每一个请求必须做到：首 chunk 初始化 prompt/state，中间 chunk 复用 state，`last_chunk=true`
后释放 state。先从 `MiniCPMO45Code2Wav._states` 的创建和清理路径读起。

下一步：[06 运行时与调试路径](06_runtime_debug.md)。
