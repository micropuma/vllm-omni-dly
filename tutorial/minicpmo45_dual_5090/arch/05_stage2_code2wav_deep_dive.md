# Stage 2 Code2Wav 深入分析 + PR #5869 CUDA Graph 优化解读

> PR #5869 对应 commit: `fc8946fc`
> 改动: 509 行新增, 17 行删除, 13 个文件
> 核心: 将 HiFTGenerator 的 inference 拆成可 graph 的前半段 + 必须 eager 的后半段, 加入 CUDA Graph 支持

---

## 第一部分：Code2Wav 阶段做什么？

### 1.1 在 Pipeline 中的位置

```
Stage 0 (Thinker)  →  hidden_states
Stage 1 (Talker)   →  codec tokens (离散语音编码)
    │
    ▼
Stage 2 (Code2Wav) →  音频波形 (waveform)
    │
    │  内部又分两步:
    │  ┌─ Flow Matching DiT:  codec tokens → mel spectrogram  (主要的计算量)
    │  └─ HiFT Vocoder:       mel spectrogram → waveform      (被 PR #5869 优化)
    │
    ▼
  最终音频输出 (.wav)
```

### 1.2 Code2Wav 模型结构图

```
MiniCPMO45Code2Wav
    │
    └── backend: BatchedToken2Wav
          │
          ├── flow: Token2Wav.flow         ← Flow Matching 模型
          │   ├── input_embedding           ← codec token → 连续表示
          │   ├── encoder (Conformer)       ← 流式编码器
          │   │   ├── pre_lookahead_layer   ← 预前瞻卷积
          │   │   └── Conformer blocks      ← 注意力 + CNN
          │   ├── encoder_proj              ← 投影层
          │   ├── spk_embed_affine_layer    ← 说话人嵌入
          │   └── decoder (CFM Decoder)     ← Conditional Flow Matching
          │       ├── rand_noise             ← 预生成随机噪声
          │       └── estimator (DiT)        ← 去噪估计器 (10 timesteps × CFG)
          │           ├── t_embedder         ← 时间步嵌入
          │           └── blocks             ← DiT blocks (Self-Attention + CNN)
          │               ├── conv           ← 因果卷积
          │               └── attn           ← 自注意力
          │
          └── hift: HiFTGenerator           ← 神经声码器
              ├── f0_predictor               ← F0 基频预测
              ├── m_source (SourceModuleHnNSF)
              │   ├── f0_upsamp             ← F0 上采样
              │   └── SineGen2              ← 正弦激励生成 (谐波 + 噪声)
              ├── conv_pre                   ← Conv1d 预处理
              ├── ups (上采样模块 × N)
              │   ├── ConvTranspose1d        ← 逐步上采样 mel → waveform 分辨率
              │   ├── source_downs           ← 源信号下采样对齐
              │   ├── source_resblocks       ← 源信号的 ResBlock
              │   └── resblocks × num_kernels ← mel 侧的 ResBlock
              ├── conv_post                  ← Conv1d → (mag, phase) 输出
              └── iSTFT + clamp              ← mag/phase → 波形 (必须 eager)
```

### 1.3 Code2Wav 数据流 (Shape 变化)

以双 5090 为例, connector 配置: `codec_chunk_frames=25`, `codec_left_context_frames=3`

```
上游 (Stage 1 Talker) 产出:
  codec tokens: (B, 25+3=28)     ← 25 新帧 + 3 左边上下文
    │
    ▼
[Step 1] Flow Encoder: tokens → hidden_states
  input_embedding: (B, 28) → (B, 28, dim_hidden)    ← 连续表示
  pre_lookahead:   (B, 28, dim_hidden) → (B, 25, dim_hidden)  ← 去掉 3 帧右上下文
  conformer:       (B, 25, dim_hidden) → (B, 25, dim_hidden)
  encoder_proj:    (B, 25, dim_hidden) → (B, 25, dim_mel?)
    │
    ▼
[Step 2] CFM Decoder (10 timesteps × CFG=2.0): hidden → mel
  t = 0..9, each step:
    x, mu, time, spk, cond → estimator (DiT) → velocity
    x = x + dt * velocity        ← 解 ODE
  output mel: (B, 25, mel_channels)    ← mel spectrogram
  token_mel_ratio = 2 → mel frames = 25×2 + left_context×2
                        = 50 + 6 = 56 frames

  但实际 mel 由 decode_cfm 的 rand_noise 长度决定, 且受 pre_lookahead 影响。
  简化理解: codec_chunk_frames=25 → 约 50 mel frames (2x upsampling)
    │
    ▼
[Step 3] HiFT Vocoder: mel → waveform         ← PR #5869 的优化目标
  详细拆解见下面第二部分
```

---

## 第二部分: HiFTGenerator 模型结构

### 2.1 HiFT 全称与原理

**HiFT** = **H**harmonic-**i**integrated **F**iltering **T**echnique (或 **Hi**Fi-GAN **F**0-**T**ransformer)

本质上是一个**源滤波器模型 (Source-Filter Model)** 风格的神经声码器:

```
F0 (基频) → 激励信号 (source)     ← 谐波 + 噪声
          │
          ├─→ STFT → (实部, 虚部)  ← 激励信号的频谱
          │
mel → Upsample + Conv + ResBlock → (mag, phase)
          │                        ← mel 侧提取的"滤波器"参数
          ├─ 融合 (source downsample + residual)
          │
          ▼
    (magnitude, phase)  →  iSTFT  →  waveform
```

类比: **人声 = 声带振动(source) × 声道滤波(filter)**。F0 控制声带振动频率, mel spectrogram 控制滤波器的形状。

### 2.2 HiFTGenerator 架构逐层拆解

```
输入:
  speech_feat (mel):   (B, mel_channels, mel_frames)
  cache_source:         (B, 1, source_cache_len)    ← 上一步的激励信号缓存
    │
    ├─[1] f0_predictor(speech_feat)
    │      mel → Conv 网络 → F0 预测值
    │      (B, mel_frames) → (B, mel_frames)
    │
    ├─[2] f0_upsamp(f0) × upsample_scale
    │      将 F0 上采样到 waveform 的时间分辨率
    │      upsample_scale = ∏upsample_rates × hop_len
    │      例如 hop_len=256, upsample_rates=[8,8,2,2] → ×16384
    │      (B, 1, mel_frames) → (B, 1, waveform_frames)
    │
    ├─[3] m_source(f0_upsampled) → 激励信号 s
    │      SineGen2: 生成谐波正弦波 + 随机噪声
    │      └─ f0 × [1, 2, 3, ...] → 谐波频率
    │      └─ sin(累计相位) × 谐波振幅
    │      └─ + 高斯噪声
    │      (B, 1, waveform_frames)
    │
    ├─[4] 用 cache_source 覆盖 s 的前几帧      ← 避免 chunk 边界 glitch
    │      s[:, :, :cache_len] = cache_source
    │
    ├─[5] _decode_pre_istft(speech_feat, s)    ← 核心, 被 PR #5869 分开 graph
    │      │
    │      ├─ _stft(s): 激励信号 → 短时傅里叶变换
    │      │   torch.stft(s) → (B, F, T, 2) → 实部 + 虚部
    │      │   s_stft: (B, n_fft+2, T)
    │      │
    │      ├─ conv_pre (mel):    Conv1d(mel_channels → base_channels, 7)
    │      │
    │      ├─ for i in range(num_upsamples):   ← 逐步上采样
    │      │   ├─ LeakyReLU
    │      │   ├─ ups[i] (ConvTranspose1d)     ← 2x 上采样
    │      │   ├─ source_downs[i](s_stft)       ← 源信号降采样对齐
    │      │   ├─ source_resblocks[i]            ← 源信号残差块
    │      │   ├─ x = x + si                     ← 融合!
    │      │   └─ for j in range(num_kernels):   ← 多尺度残差块
    │      │       resblocks[i*num_kernels+j](x)
    │      │
    │      ├─ LeakyReLU → conv_post: Conv1d(ch → n_fft+2, 7)
    │      │
    │      ├─ magnitude = exp(x[:n_fft//2+1, :])      ← 对数幅度
    │      └─ phase     = sin(x[n_fft//2+1:, :])       ← 相位 (sin 压缩)
    │
    └─[6] _finalize_decode(magnitude, phase)   ← 必须 eager (因为 torch.istft)
           ├─ clip(magnitude, max=1e2)
           ├─ real = mag × cos(phase)
           ├─ imag = mag × sin(phase)
           ├─ torch.istft(complex(real, imag)) → waveform
           │   ↑ NOLA 校验触发 CPU-GPU sync → 不能用 CUDA Graph 捕获!
           └─ clamp(waveform, -0.99, 0.99)
```

### 2.3 关键 Hyperparameters

```yaml
# HiFTGenerator 包名参数 (来自 checkpoint)
in_channels: 80          # mel 通道数
base_channels: 512        # 基通道数
upsample_rates: [8, 8, 2, 2]     # 总上采样率 = 256 (= 8×8×2×2)
istft_params:
  n_fft: 16               # FFT 点数
  hop_len: 4              # STFT 帧移

# 所以 waveform 上采样率 = 256 × 4 = 1024?
# 实际是 upsample_rates 乘积 × hop_len = 256 × 4 = 1024 倍
# mel (50Hz frame rate) → waveform (24kHz) = 24000/50 = 480 倍?
# 实际上不同的实现上采样率可能不同
```

---

## 第三部分: PR #5869 做什么？为什么有效？

### 3.1 核心问题: `torch.istft()` 不能 CUDA Graph 捕获

```python
# torch.istft 内部会做 NOLA (Non-Overlap-Add) 校验:
# 1. 调用 torch.stft() 在 CPU 上验证 window 的一致性
# 2. 这会触发隐式 CPU-GPU sync
# 3. CUDA Graph 捕获期间任何 CPU sync 都会失败
```

**解决方案**: 把 HiFTGenerator.inference 拆成两段:

```
之前:
  inference(mel, cache):
    [f0 → source → decode → istft → clamp]  ← 整块, 不能 graph

之后 (PR #5869):
  _inference_pre_istft(mel, cache):
    [f0 → source → decode → (magnitude, phase)]  ← 可以 CUDA Graph 捕获!
  _finalize_decode(magnitude, phase):
    [istft → clamp]                                ← 仍然 eager, 但很快
```

**关键洞察**: `_inference_pre_istft` 占了 ~85% 的计算量 (CNN + ResBlock + 上采样等), `torch.istft()` 本身只占 ~15% 且主要是内存搬运。把大头 graph 了, 小头留 eager, 效果已经很好了。

### 3.2 HiFTGraphWrapper 设计

```python
class HiFTGraphWrapper:
    """
    管理 HiFT 推理的 CUDA Graph 生命周期:
    - 预捕获: 固定形状 (initial chunk, cached chunk)
    - 懒捕获: 变长尾 chunk, 最多 max_lazy_graphs=8 个
    - 回退: batch_size 不支持 或 懒图到上限时, 退回到 eager
    """
```

### 3.3 捕获的形状桶 (Bucket) 推导

从 connector 配置推导:

```python
def derive_capture_bucket_size(self):
    # codec_chunk_frames = 25, codec_left_context_frames = 3
    # pre_lookahead_len = 3 (默认)
    # flow_upsample_rate = 2  (token → mel 倍数)

    chunk_mel_frames = (25 + 3 - 3) × 2 = 50  # 常规 chunk 的 mel frames

    # 两个 bucket:
    # 1. 初始 chunk:       (mel_frames=50, source_cache=0)      ← 第一个 chunk, 无缓存
    # 2. 后续缓存 chunk:   (mel_frames=50+mel_cache, source_cache=source_cache_len) ← 带缓存
    return [50, 50 + mel_cache], [0, source_cache_len]
```

`mel_cache_len` 和 `source_cache_len` 来自 token2wav 的参数, 控制 HiFT 的跨 chunk smooth。典型值:
- `mel_cache_len ≈ 400` (保留前一步的 mel 尾帧)
- `source_cache_len ≈ 1920` (保留前一步的激励信号尾帧)

这就产生了两个预捕获的 shape:
- `(1, 80, 50)`: 第一个 chunk (无缓存)
- `(1, 80, 50 + mel_cache_len)`: 后续 chunk (带缓存)

变长的最后一个 chunk 通过懒捕获处理。

### 3.4 capture 过程

```python
def _capture(self, batch_size, mel_frames, source_cache_len):
    # 1. 创建静态 tensor (这些 tensor 的地址在 capture 后不能变)
    static_mel = zeros(batch_size, mel_channels, mel_frames)
    static_source_cache = zeros(batch_size, 1, source_cache_len)

    # 2. warmup (3 次, 确保 CUDA kernel 已编译)
    with separate_stream:
        for _ in range(3):
            warmup_outputs = self.graph_fn(static_mel, static_source_cache)

    # 3. capture
    graph = CUDAGraph()
    with torch.cuda.graph(graph):
        static_outputs = self.graph_fn(static_mel, static_source_cache)

    # 4. 保存 graph + 静态 buffer (replay 时复用)
    self.graph[key] = graph
    self.static_speech_inputs[key] = static_mel
    self.static_magnitude_outputs[key] = static_outputs[0]
    ...
```

### 3.5 replay 过程

```python
def replay(self, speech_feat, cache_source):
    batch_size = speech_feat.shape[0]
    num_frames = speech_feat.shape[2]
    cache_len = cache_source.shape[2]

    # 1. 匹配 bucket (向上取整 batch_size)
    target_b = next(b for b in sorted(capture_batch_sizes) if b >= batch_size)
    key = (target_b, num_frames, cache_len)

    # 2. 如果 key 没有 graph → 懒捕获 (最多 8 个)
    if key not in self.graph:
        if lazy_graph_count >= max_lazy_graphs:
            return self.decode_fn(...)        # 回退 eager
        self._capture(*key)
        lazy_graph_count += 1

    # 3. 拷贝输入 → replay → 拷贝输出
    static_inputs[:batch_size].copy_(speech_feat)
    static_cache[:batch_size].copy_(cache_source)
    self.graph[key].replay()                  # ← 只放 GPU kernel, 无 CPU overhead!
    output = static_output[:batch_size].clone()
    # 4. 做 istft+clamp (仍然是 eager)
    return self.finalize_fn(magnitude, phase), source_output.clone()
```

### 3.6 为什么能快到 30ms → 5ms?

```
之前 (全 eager):
  每个 HiFT chunk inference:
    - CPU 逐个发出 ~200 个 CUDA kernel (每一层 conv, activation, resblock...)
    - 每个 kernel launch 有 ~5-10µs 开销
    - 200 × 10µs = 2ms 的纯 launch overhead
    - 加上 kernel 之间的数据依赖导致 GPU 等 CPU
    - ≈ 30ms

之后 (CUDA Graph):
  - 只做 1 次 graph replay → 1 个"超级 kernel"
  - 消除所有 kernel launch overhead
  - 消除 CPU→GPU 同步
  - GPU 可以连续执行所有 kernel 不中断
  - ≈ 5ms (6x speedup!)
```

**一个请求 ~10 个 chunk: 250ms → 43ms 累计节省。**

### 3.7 其他改进点

PR #5869 还做了一些低调的优化:

1. **Buffer 注册**: `harmonic_ids` 和 `stft_window` 从每次创建 Tensor 改为 `register_buffer(persistent=False)`
   ```python
   # 之前: 每次 forward 都创建新 tensor
   fn = torch.multiply(f0, torch.FloatTensor([[range(1, harmonic_num+2)]]).to(f0.device))

   # 之后: 用预注册的 buffer
   fn = torch.multiply(f0, self.harmonic_ids)
   ```
   避免每次 forward 的 `torch.FloatTensor` + `.to(device)` 开销

2. **stft_window 不每次 `.to(device)`**: `register_buffer` 自动跟随模型到正确的 device, 省掉了 `window=self.stft_window.to(x.device)` 的拷贝

---

## 第四部分: 如何调试和 Profile 这个 PR

### 4.1 启用 HiFT CUDA Graph

在你的 deploy.yaml connector 配置中加入:

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
    extra:
      codec_chunk_frames: 25
      codec_left_context_frames: 3
      enable_hift_graph: true           # ← 启用 HiFT CUDA Graph
      # hift_graph_capture_batch_sizes: [1, 2]  # 可选: 多 batch size
```

启动服务后会看到日志:
```
INFO: Enabling HiFT CUDA Graph with batch sizes [1]
INFO: Captured HiFT CUDA Graph for shape (1, 50, 0)
INFO: Captured HiFT CUDA Graph for shape (1, 450, 1920)
INFO: HiFT CUDA Graph captured successfully
```

### 4.2 对比 A/B 实验

```bash
# A: 关闭 HiFT Graph
# 在 deploy.yaml 中设置 enable_hift_graph: false (或不写)
vllm omni serve openbmb/MiniCPM-o-4_5 --deploy-config deploy.yaml

# B: 开启 HiFT Graph
# 在 deploy.yaml 中设置 enable_hift_graph: true
vllm omni serve openbmb/MiniCPM-o-4_5 --deploy-config deploy.yaml

# 对 A 和 B 发同样的请求, 对比音频质量和延迟
```

### 4.3 PyTorch Profiler 分析

在 `cuda_graph_wrapper.py` 里加 profiling:

```python
# 加到 replay 方法里
import torch.profiler as profiler

with profiler.profile(activities=[
    profiler.ProfilerActivity.CPU,
    profiler.ProfilerActivity.CUDA,
]) as prof:
    for _ in range(10):
        speech, source = self.hift_graph_wrapper.replay(mel, source_cache)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
prof.export_chrome_trace("hift_graph_trace.json")
```

### 4.4 查看 Graph 捕获与回退日志

```python
# cuda_graph_wrapper.py 已经有完善的日志:
# "Falling back to eager HiFT inference during an active stream capture"
# "Falling back to eager HiFT inference for unsupported batch size %d"
# "Lazily capturing HiFT CUDA Graph for shape %s"
# "Falling back to eager HiFT inference after reaching the lazy Graph limit"
```

用 `grep "HiFT" <server_log>` 即可看到所有 graph 活动。

### 4.5 校验音频输出一致性

Graph 路径和 eager 路径的输出应该数值一致:

```bash
# 跑 PR 里提供的测试
pytest -v \
    tests/model_executor/models/minicpmo_4_5/test_cuda_graph_wrapper.py \
    tests/model_executor/models/step_audio2/test_hift_parity.py \
    tests/model_executor/models/minicpmo_4_5/test_code2wav_batching.py
```

---

## 第五部分: Code2Wav 完整 Shape 追踪

### 5.1 一个 chunk 的维度变化

```
上游 Stage 1 产出:
  codec tokens:  (B, 28)                     ← 25 chunk + 3 left context
    │
    ▼ Flow Encoder
  hidden:        (B, 28, dim_hidden)          ← Conformer 编码
    │  pre_lookahead 裁剪掉右 3 帧:
    ├─→ CFM Decoder 输入: (B, 25, dim_hidden)
    │
    ▼ CFM Decoder (10 timesteps × CFG)
  mel:           (B, mel_channels=80, ~50)    ← 去噪后的 mel spectrogram
    │  (~50 = 25 chunk × 2 upsample)
    │
    ▼ HiFT (现在被 CUDA Graph 加速)
  waveform:      (B, samples)                 ← 最终音频
```

### 5.2 为什么有 mel cache 和 source cache

```python
# decode_batch 中:
old_mel = torch.cat([state.hift_cache["mel"] for state in states], dim=0)
old_source = torch.cat([state.hift_cache["source"] for state in states], dim=0)
mel = torch.cat((old_mel, chunk_mel), dim=2)       # 拼接旧 + 新 mel
speech, source = self._hift_inference(mel, old_source)
```

**原因**: HiFT 的上采样卷积有感受野, 如果只给当前 chunk 的 mel, chunk 边界会产生不连续的 artifact。保留前一个 chunk 的尾部 mel 和 source 作为"过桥", 再用 `_fade_in_out` 做 overlap-add 平滑过渡。

```
Chunk N-1 末尾           Chunk N 开头
...|████████████▓▓▓▓▓▓▓▓|████████████...
               ← overlap →
        旧语音 fade-out | 新语音 fade-in
```

---

## 总结: PR #5869 的三层优化

| 层 | 做了什么 | 节省了什么 |
|----|---------|-----------|
| 拆分 pre/post | `_inference_pre_istft`(graphable) + `_finalize_decode`(eager) | 使 CUDA Graph 成为可能 |
| CUDA Graph 捕获 | 预捕获固定 bucket, 懒捕获变长 tail | 消除 ~200 次 kernel launch overhead |
| Buffer 注册 | harmonic_ids, stft_window → register_buffer | 消除每次 forward 的 tensor 创建 + 拷贝 |

**效果: HiFT 每 chunk 30ms → 5ms, 累计 250ms → 43ms。**
