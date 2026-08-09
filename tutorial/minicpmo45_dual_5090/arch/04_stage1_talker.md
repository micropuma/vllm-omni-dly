# 04. Stage 1: Talker

返回 [学习索引](README.md)。主实现：
[minicpmo_4_5_omni_tts.py](../../../vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py)。

## 阅读顺序

1. `MiniCPMO45OmniTTSForConditionalGeneration.__init__`
2. `_init_native_talker()`
3. `_build_condition_embeddings()`
4. Talker `forward()`
5. codec sampling 和 `make_omni_output()`

## 模型结构

```text
Stage 0 handoff
  tts_token_ids [N]
  tts_hidden_states [N, 4096]
          |
          +-> emb_text
          +-> projector_semantic: 4096 -> 768
          |
          v
20-layer Llama-style Talker, hidden=768
          |
          v
head_code -> 6562-class codec token
```

Talker 配置：20 层、12 attention heads、12 KV heads、head dim 64、最大位置长度 4096。
它是标准 AR Transformer，因此同样有 paged KV cache；每 token 的 BF16 K/V 开销是 60 KiB。

## 要验证的对象

调试 Stage 1 时，先不接 Stage 2，只验证：

```text
输入 handoff 是否 token/hidden 对齐
condition embedding 是否为 [N + boundary, 768]
每个 decode step 是否只产生一个 codec token
codec token 是否落在 [0, 6561]
```

codec token accumulation 和跨 stage 发送不属于 Talker 模型本身，而在
[02 Stage 边界与传输契约](02_stage_transfers.md) 中的 processor 完成。

下一步：[05 Stage 2: Code2Wav](05_stage2_code2wav.md)。
