# 02. Stage 边界与传输契约

返回 [学习索引](README.md)。实现都在
[minicpmo_4_5_omni.py](../../../vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py)。

## Stage 0 -> Stage 1: `llm2tts`

从 `llm2tts()` 开始读。它不是简单转发整个 Thinker 输出，而是：

1. 取得 Stage 0 的 `latent` / `hidden_states`；
2. 在 prompt + completion token 中定位 TTS 起止标记；
3. 切出文本 token 和对应 hidden-state 行；
4. 调用 `set_tts_handoff()` 写入下游请求的附加信息。

目标契约：

```text
tts_token_ids:       [N], int64
tts_hidden_states:   [N, 4096], float32 transport payload
request_id:          同一个请求的稳定 ID
```

关键不变量：`N` 必须相同。token 与 hidden state 一旦错位，Talker 仍可能运行，但生成内容会错误或静音。

## Stage 1 -> Stage 2: `tts2code2wav_async_chunk`

该函数将 Stage 1 每一步产生的 codec token delta 按 `request_id` 聚合。默认配置：

```yaml
codec_chunk_frames: 25
codec_left_context_frames: 3
```

语义是：Talker 逐 codec token 自回归生成；累计 25 个新 token 后发送一个音频 chunk。除首个
chunk 外，payload 还带上前 3 个 codec token 作为左上下文。

发送结构：

```text
OmniPayloadStruct
  codes.audio: [left_context..., new_codec_tokens...]
  meta.request_id
  meta.chunk_seq
  meta.codec_chunk_frames
  meta.codec_left_context_frames
  meta.last_chunk
```

先读异步函数，再对照 `tts2code2wav_full_payload()` 理解非流式路径，最后读
`tts2code2wav_token_only()` 理解 Stage 2 scheduler 的占位 token。

## 建议的断点

在本文件中先加日志或断点，不要先改模型：

```text
llm2tts: tts_token_ids / tts_hidden_states 的 shape
async chunk: pending 的长度、chunk_seq、last_chunk
payload: codes.audio 的长度和左上下文长度
```

下一步：[03 Stage 0: Thinker](03_stage0_thinker.md)。
