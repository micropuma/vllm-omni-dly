# PR #5188 深入分析：Thinker 模型架构 + Multimodal Encoder 内存优化

> 对应 commit: `d688aa82` → [Model] Optimize MiniCPM-o multimodal encoder memory (#5188)
> 更改文件: `minicpmo_4_5_omni_llm.py` (47 行改动), `test_vision_batching.py` (175 行新增测试)

---

## 第一步：整个 Thinker 模型 forward 代码解读

### 1.1 调用全景图

把 Thinker (Stage 0) 的一次推理拆成 6 步。先看代码入口 `MiniCPMO45OmniLLMForConditionalGeneration.forward()` (line 4519)：

```
forward(input_ids, positions, **kwargs)           # kwargs 里有 pixel_values, audio_features 等
  │
  ├─[1] get_multimodal_embeddings(**kwargs)        # 从 kwargs 中提取图片/音频，通过 encoder 转成 embedding
  │     ├─ _parse_and_validate_multimodal_inputs() # 解析 pixel_values/audio_features/embeds
  │     ├─ _process_vision_input(image_input)      # 图片: VPM → Resampler → (B, 64, embed_dim)
  │     │     └─ get_vision_hidden_states()        #    ↓ 这是 PR #5188 的核心改动点
  │     └─ _process_audio_input(audio_input)       # 音频: APM → AvgPool → Projector → (B, N, embed_dim)
  │           └─ get_audio_hidden_states()         #    ↓ 这也是 PR #5188 的改动点
  │
  ├─[2] get_input_embeddings(input_ids, multimodal_embeddings)
  │     ├─ llm.get_input_embeddings(input_ids)     # 文本 token → embedding
  │     └─ merge_multimodal_embeddings()           # 用图片/音频 embedding 替换占位 token
  │
  ├─[3] get_input_embeddings(input_ids, dummy_embeddings)
  │     # 再算一遍纯文本 embedding, 作为 text_inputs_embeds 返回 (给下游 Talker 用)
  │
  └─[4] llm.model(input_ids, positions, inputs_embeds=...)
        # Qwen2/Qwen3 标准 Transformer decode
```

### 1.2 每一步的输入输出

| 步骤 | 输入 | 输出 | 备注 |
|------|------|------|------|
| `get_multimodal_embeddings` | kwargs 中的 `pixel_values`, `audio_features` | `tuple[Tensor]`, 每个元素是一个图片/音频的 embedding | 不上 GPU 的文本都被展开的 placeholder token 跳过 |
| `get_input_embeddings` | `input_ids` + `multimodal_embeddings` | `(1, total_seq_len, embed_dim)` inputs_embeds | placeholder token 被替换为图片/音频特征 |
| `llm.model` | `inputs_embeds` | `(1, total_seq_len, embed_dim)` hidden_states | 标准的 Qwen decoder-only forward |
| **返回值** | — | `(text_inputs_embeds, hidden_states)` | text_inputs_embeds 给 Stage 1 Talker |

### 1.3 关键数据流

```text
用户请求: "描述这张图片" + 一张 448x448 图片

prompt tokenizer 后:
  input_ids = [128244, ..., ...]   # 128244 是 placeholder token, 对应图片
                                    # 后面是 "描述这张图片" 的 token

kwargs = {
  "pixel_values": [Tensor(3, 448, 448)],  # 原始图片
  "tgt_sizes":    [Tensor([32, 32])],      # 448/14 = 32, patch grid 32x32
}


get_multimodal_embeddings():
  1. 图片 → VPM(SiglipVision) → (1, 1024, 1152)   # 1024 = 32*32 patches
  2. Resampler → (1, 64, embed_dim)                # 64 个 query token

get_input_embeddings():
  3. [128244, tok1, tok2, ...] → embedding 查表
     → [E_128244, E_tok1, E_tok2, ...]            # E_128244 会被替换
  4. merge_multimodal_embeddings:
     → [img_feat[0], img_feat[1], ..., img_feat[63], E_tok1, E_tok2, ...]
     # 一个 128244 被替换为 64 个 image feature

llm.model():
  5. Qwen decoder 逐 token 解码
     → hidden_states
```

---

## 第二步：Thinker 模型架构解读

### 2.1 架构全景

```
MiniCPMO45OmniLLMForConditionalGeneration  (Thinker)
│
├── image_processor: MiniCPMVImageProcessor   ← CPU 端图片预处理
│
├── vpm: SiglipVisionTransformer              ← 视觉编码器
│   ├── embeddings: SiglipVisionEmbeddings
│   │   ├── patch_embedding: Conv2d(3→1152, kernel=14, stride=14)
│   │   └── position_embedding: Embedding(4900, 1152)
│   ├── encoder: SiglipEncoder (26 层, 当 drop_vision_last_layer=True)
│   │   └── layers [0..25]: SiglipEncoderLayer
│   │       ├── layer_norm1 → SelfAttention(Q/K/V/Out) → + residual
│   │       └── layer_norm2 → MLP(1152→4304→1152, GELU) → + residual
│   └── post_layernorm: LayerNorm(1152)
│
├── resampler: Resampler                      ← 视觉特征压缩
│   ├── query: Parameter(64, 2560)            ← 可学习 query 向量
│   ├── kv_proj: Linear(1152→2560)
│   ├── attn: MultiheadAttention(2560, 20 heads)
│   ├── ln_q, ln_kv, ln_post: LayerNorm 各一
│   └── proj: Parameter(2560, 2560)
│
├── apm: MiniCPMWhisperEncoder                ← 音频编码器
│   ├── conv1: Conv1d(128→1280) ⇒ GELU
│   ├── conv2: Conv1d(1280→1280) ⇒ GELU
│   ├── embed_positions: Embedding(1500, 1280)
│   └── layers [0..N]: MiniCPMWhisperEncoderLayer
│
├── audio_avg_pooler: AvgPool1d(5, stride=5)  ← 音频 pooling 降采样
├── audio_projection_layer: MultiModalProjector  ← 音频维度对齐
│   ├── linear1: Linear(320→2560) → ReLU
│   └── linear2: Linear(2560→2560)
│
└── llm: Qwen2ForCausalLM / Qwen3ForCausalLM  ← 语言模型
    └── 标准 Decoder-only Transformer
```

### 2.2 视觉路径深入 (一张图片的旅程)

```
原始图片 (3, 448, 448)
    │
    v
SiglipVisionEmbeddings.forward():                    # line 1005
  patch_embedding: Conv2d(3→1152, k14, s14)
    → (1152, 32, 32)                                 # 切分为 32×32 个 patch
  flatten + transpose
    → (1024, 1152)                                    # 每 patch 一个 1152-dim 向量
  + position_embedding (2D 分桶位置编码)
    → (1024, 1152)
    │
    v
SiglipEncoder.forward():                             # line 1440
  for layer in layers[0..25]:                        # 26 层 Transformer
    hidden_states = PreNorm → SelfAttn → +residual   # 每层中间产生 (1024, 1152) 的激活值
    hidden_states = PreNorm → MLP    → +residual
  → (1024, 1152)
    │
    v
post_layernorm
  → (1024, 1152)                                     # vision features
    │
    v
Resampler.forward():                                 # line 1739
  kv_proj: 1152 → 2560 (对齐 LLM 维度)
  + 2D sin-cos position embedding
  CrossAttention(q=learnable_query(64,2560), kv=vision_features+pos)
  ln_post → @proj
  → (64, 2560)                                       # 64 个 image token
```

**关键数字：**
- 一张 448×448 图片 → 1024 个 vision token (patch)
- Resampler 压缩到 64 个 image token
- 高分辨率图片 (多 slice 模式) → 例如 10 slices → 10240 个 vision token → 还是 640 个 image token
- 每个 SiglipEncoderLayer 的中间激活：`(B, N_patches, 1152)`，其中 N_patches 可达 10240

### 2.3 音频路径深入

```
原始音频波形 → mel spectrogram → (80, frames)
    │
    v
conv1(mel→d_model) → GELU → conv2 → GELU           # 2 层 CNN，序列长度减半
    │
    v
+ embed_positions                                     # 位置编码
    │
    v
Whisper Encoder Layers × N                            # 每层: PreNorm→Attn→+res, PreNorm→MLP→+res
    │
    v
audio_projection_layer: (audio_dim → embed_dim)       # 例如 320 → 2560
    │
    v
audio_avg_pooler: AvgPool1d(kernel=5, stride=5)       # 序列长度压缩 5 倍
    │
    v
最终 audio embeddings: (B, seq_len//5, embed_dim)
```

### 2.4 两个 `json.dumps` 路径的区别

代码里有两个图片处理函数，注意区分：

| 函数 | 调用者 | 路径 |
|------|--------|------|
| `_process_image_input` (line 3927) | 被 `get_multimodal_embeddings` V1 路径调用 | 已经被 PR #5188 优化过后就很少用了 |
| `get_vision_hidden_states` (line 4174) | 被 `_process_vision_input` (line 4223) 调用 | V2.6 兼容路径，当前主用 |

当前 serving 走的是 `_process_vision_input` → `get_vision_hidden_states` 这条路径，也是 PR #5188 改动的函数。

---

## 第三步：PR #5188 做了什么？为什么有效？

PR #5188 有两个独立的改动，分别针对视觉编码器和音频编码器。两者都用的是**同一个核心思想**。

### 3.1 改动一：Vision Encoder 分批处理

#### 改动前 (旧代码)

```python
# get_vision_hidden_states 的旧实现
vision_embedding = self.vpm(
    all_pixel_values,                               # shape: (B, 3, H, W)
    patch_attention_mask=patch_attn_mask.unsqueeze(1),
    tgt_sizes=tgt_sizes,
)
# 一次性把所有 B 个 image slices 喂给 VPM
return self.resampler(vision_embedding, tgt_sizes)
```

#### 改动后 (新代码)

```python
vision_batch_size = max(1, int(self.config.vision_batch_size))  # 默认 16

if B <= vision_batch_size:
    return self.resampler(encode_vision(0, B), tgt_sizes)

# 大于 vision_batch_size 时，分批处理
vision_embeddings = [
    encode_vision(start, min(start + vision_batch_size, B))
    for start in range(0, B, vision_batch_size)
]
return self.resampler(torch.cat(vision_embeddings, dim=0), tgt_sizes)
```

#### 为什么有效？

问题的根源在 `SiglipEncoder.forward()` (line 1440)。它是一个 **26 层的 Transformer encoder**：

```python
for encoder_layer in self.layers:      # 26 层
    hidden_states = encoder_layer(hidden_states, attention_mask)
    # ↑ 每层中间都会产生 (B, N_patches, 1152) 的激活张量
```

以一张高分辨率图片 10 slices 为例：
- 每个 slice 有 ~1024 个 patches，共 ~10240 个 patches
- 每层中间激活: `(10, 10240, 1152)` × sizeof(bfloat16) ≈ **235 MB**
- **26 层全部存在于显存中时（即使不保留梯度），前一层释放、后一层分配的峰值窗口里，至少同时有当前层和下一层的中间结果 ≈ 470 MB**

分批后 (batch_size=16，但 slices 通常是 1-10 个，实际 B 不会很大):
- 每次只处理 `vision_batch_size` 个 slices，例如 5 个
- 每层激活: `(5, 10240, 1152)` ≈ **117 MB** → 峰值减半

**核心原理（所有 Transformer encoder 都适用）：**

```
全部一次性 forward:
  Layer 1: alloc(B, N, D) → compute → keep (等 Layer 2 消费)
  Layer 2: alloc(B, N, D) → compute → keep (等 Layer 3 消费)
  ...
  峰值 ≈ 2 × (B, N, D) = 2 × B × N × D × sizeof(dtype)


分批 forward (chunk_size = B/2):
  Chunk 1:
    Layer 1: alloc(B/2, N, D) → compute → keep
    ...
  Chunk 2:  (chunk 1 已释放)
    Layer 1: alloc(B/2, N, D) → compute → keep
    ...
  峰值 ≈ 2 × (B/2, N, D) = B × N × D × sizeof(dtype)  → 峰值减半！
```

**本质是以时间换空间**：多跑几次 forward pass，每次只处理一部分，但每次中间激活都更小。

### 3.2 改动二：Audio Encoder 避免保存所有中间层 Hidden States

#### 改动前 (旧代码)

```python
# get_audio_hidden_states 的旧实现
audio_states = self.apm(
    wavforms,
    attention_mask=audio_attention_mask,
    output_hidden_states=True,          # ← 问题在这里！
).hidden_states[self.audio_encoder_layer]
```

#### 改动后 (新代码)

```python
selects_final_layer = self.audio_encoder_layer == -1
audio_outputs = self.apm(
    wavforms,
    attention_mask=audio_attention_mask,
    output_hidden_states=not selects_final_layer,   # ← 只有需要时才算
)
if selects_final_layer:
    audio_states = audio_outputs.last_hidden_state  # ← 直接取最后一层
else:
    audio_states = audio_outputs.hidden_states[self.audio_encoder_layer]
```

#### 为什么有效？

这是 MiniCPM-o 4.5 的**实际配置决定的**：

```python
# 模型初始化时 (line 3912)
self.audio_encoder_layer = -1   # ← 默认值就是 -1，即用最后一层
```

所以 `self.audio_encoder_layer == -1` 是**最常见的情况**。在这种情况下：

**旧代码：**
```python
output_hidden_states=True
# Whisper 编码器输出:
# hidden_states = (embedding_output, layer_0_out, layer_1_out, ..., layer_N_out)
# 这是一个 tuple，保存了 N+1 个 (B, seq_len, d_model) 形状的张量
# 然后只取最后一个: hidden_states[-1]
# 但所有中间层的输出都已经分配并占用了显存！
```

假设 batch=4，音频 seq_len=3000，d_model=1280:
- **一个中间层**: `(4, 3000, 1280)` × 2 bytes (bfloat16) = **29.3 MB**
- Whisper 通常有 ~32 层 → `32 × 29.3 = 937 MB`
- 而且这些张量**在 forward 完成前都不能释放**

**新代码：**
```python
output_hidden_states=False
# Whisper 编码器输出:
# last_hidden_state: (4, 3000, 1280) → 29.3 MB
# hidden_states: None
# 省掉了 900+ MB 的无用中间结果！
```

**本质是避免产生不需要的中间结果**：不需要中间层的 hidden_states 就告诉模型不要输出它们。这是一个非常常见的 Python/PyTorch 优化——"不要计算你不用的东西"。

### 3.3 两个改动的共性

两个改动都是**减少 Transformer Encoder 前向传播中的峰值显存占用**，但用的是不同手段：

| 改动 | 手段 | 适用场景 |
|------|------|---------|
| Vision Batching | **分批处理**：把大 batch 拆小 | 高分辨率多 slice 图片 |
| Audio Layer Select | **按需计算**：不保存不需要的中间结果 | `audio_encoder_layer == -1` (默认) |

### 3.4 实际的显存节约量

用作者的 benchmark 数据来估算：

**Vision Batching 场景（高分辨率图片，10 slices）：**
- 10 slices × 1024 patches = 10240 vision tokens
- 26 层 SigLIP × 每层激活 `(B, N, 1152)` bfloat16
- 全 batch: 峰值 ≈ `2 × 10 × 10240 × 1152 × 2 / 1024^3` ≈ **0.44 GB** (只算激活，不算模型参数)
- 分批 (chunk=5): 峰值 ≈ `2 × 5 × 10240 × 1152 × 2 / 1024^3` ≈ **0.22 GB**

这个数字看起来不大，但要注意：
1. vLLM serving 时 GPU 显存被 KV cache 大量占用，每一点都很珍贵
2. 如果同时有多个请求（`max_num_seqs=4`），就是 `4 × 0.22 GB` 的差异
3. 音视频混合场景下，vision encoder + audio encoder 同时工作的显存压力更大

**Audio Layer Select 场景（默认情况）：**
- 一张 Whisper 中间层 hidden state: 几十 MB
- 32 层 × 几十 MB ≈ 近 1 GB
- 完全避免，不产生任何开销

---

## 补充：结合你的架构学习

在复现这个 PR 时，建议你关注以下代码位置：

```
minicpmo_4_5_omni_llm.py

line 1425  SiglipEncoder.forward()          ← visual encoder 的 26 层循环
line 1440  → 中间激活 (B, N, 1152) 在这里产生
line 4174  get_vision_hidden_states()       ← PR #5188 改动点 1
line 4201  → encode_vision() 闭包            ← 分批策略
line 4214  → vision_batch_size 分界线
line 4277  get_audio_hidden_states()        ← PR #5188 改动点 2
line 4338  → selects_final_layer 分界线
line 4519  forward()                        ← Thinker 完整 forward 入口
```

---

## 动手实验

在你的双 5090 上验证这个 PR 的效果：

```bash
# 1. 切到 PR 之前的 commit
git checkout d688aa82^

# 2. 构造一个多 slice 高分辨率图片的请求
#    (可以用 offline.py 构造一张 1792×1344 的图片, 会被切成 10 slices)

# 3. 记录显存使用
nvidia-smi --query-gpu=memory.used --format=csv -l 1

# 4. 切回 PR 之后
git checkout d688aa82

# 5. 同样的请求, 对比显存

# 6. 对比 vision_batch_size=1 vs 16 的差异
#    在 deploy.yaml 的 model_config 里覆盖 vision_batch_size
```
