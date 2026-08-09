# 03. Stage 0: Thinker

返回 [学习索引](README.md)。主实现：
[minicpmo_4_5_omni_llm.py](../../../vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_llm.py)。

## 阅读顺序

1. `MiniCPMOConfig`：从 checkpoint 配置读 vision、audio、TTS 子配置。
2. `MiniCPMO45OmniLLMProcessingInfo`：多模态 token 数量和 dummy input 预算。
3. `MiniCPMO45OmniLLMForConditionalGeneration.__init__`：组装子模型。
4. `get_vision_hidden_states()`：图片到 LLM embedding。
5. `get_audio_hidden_states()`：音频到 LLM embedding。
6. `forward()`：拼接 embedding，调用 LLM，产出 hidden states。

## 模型结构

```text
image -> SigLIP Vision Encoder -> Resampler --------+
                                                    |
audio -> Whisper Encoder -> Pooling -> Projection --+-> Qwen3-style LLM
                                                    |
text token embedding ------------------------------+
                                                    |
                                                    +-> text logits + [S, 4096] hidden states
```

配置中的 `attention_bias=false` 使源码选择 `Qwen3ForCausalLM`。当前 Thinker 为 36 层、
hidden size 4096、32 Q heads、8 KV heads 的 AR LLM；它有标准 prefill/decode 和 KV cache。

## Stage 0 输出

统一外壳在
[minicpmo_4_5_omni.py](../../../vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py)
的 `forward()` 中将 Thinker 输出封装为：

```python
OmniOutput(
    text_hidden_states=text_hidden_states,
    multimodal_outputs={"latent": text_hidden_states},
)
```

`latent` 随后由 `llm2tts()` 按 TTS 文本区间裁切。不要假设整个 `[S, 4096]` 都会进入 Stage 1。

下一步：[04 Stage 1: Talker](04_stage1_talker.md)。
