# 06. 运行时与调试路径

返回 [学习索引](README.md)。只有在读完前三个 stage 和两个边界后，再进入这一层。

## 启动和配置

- [stage_config.py](../../../vllm_omni/config/stage_config.py)：`StagePipelineConfig` 和 deploy 字段。
- [stage_engine_startup.py](../../../vllm_omni/engine/stage_engine_startup.py)：每个 stage 如何创建 engine。
- [双 5090 部署配置](../../../../tutorial/minicpmo45_dual_5090/deploy.yaml)：GPU 0 为 Thinker，GPU 1 共置 Talker 和 Code2Wav。

## 调度和传输

- [orchestrator.py](../../../vllm_omni/engine/orchestrator.py)：stage input processor 的调用入口。
- [omni_scheduling_coordinator.py](../../../vllm_omni/core/sched/omni_scheduling_coordinator.py)：跨 stage 请求协调。
- [stage input processor](../../../vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py)：MiniCPM 的语义转换层。

## 推荐调试顺序

1. 单请求、`async_chunk=false`：验证完整 Stage0 -> Stage1 -> Stage2 数据契约。
2. 单请求、`async_chunk=true`：记录 `chunk_seq` 和 `last_chunk`。
3. 两个并发请求：确认每个 `request_id` 的 pending codec、flow cache、HiFT cache 完全隔离。
4. 中止请求：确认 `tts2code2wav_async_chunk()` 清除 accumulator，Stage 2 释放 request state。
5. 最后才打开 `max_num_seqs=4` 的连续批处理。

## 每阶段必须观察的指标

| Stage | 正确性 | 显存/性能 |
|---|---|---|
| 0 | 多模态 token 数、文本、`latent[S,4096]` | KV blocks、prefill 峰值 |
| 1 | TTS token/hidden 对齐、codec ids、EOS | KV blocks、decode token/s |
| 2 | `chunk_seq` 连续、无边界爆音、最终 waveform | flow/HiFT workspace、每 request cache |

当边界数据出现问题时，优先检查 processor；当输出内容错误时，再进入对应 stage 模型；当只有高并发失败时，再检查 scheduler 和 connector。
