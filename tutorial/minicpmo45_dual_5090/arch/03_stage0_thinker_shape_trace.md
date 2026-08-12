# Stage 0 Thinker：完整 Shape 变化与每一步的「为什么」

> 前提：一张 448×448 RGB 图片 + prompt "描述这张图片"
> 关键常量：patch_size=14, vision_hidden=1152, query_num=64, llm_hidden=2560

---

## 总览

```
原始图片 (3, 448, 448)
    │
    └──[1]──→ SiglipVisionEmbeddings      (3, 448, 448)  → (1024, 1152)
    └──[2]──→ SiglipEncoder ×26           (1024, 1152)    → (1024, 1152)
    └──[3]──→ post_layernorm              (1024, 1152)    → (1024, 1152)
    └──[4]──→ Resampler.kv_proj           (1024, 1152)    → (1024, 2560)
    └──[5]──→ Resampler CrossAttention    (1024, 2560)    → (64, 2560)
    └──[6]──→ merge → LLM forward           (N, 2560)     → (N, 2560)
```

下面逐步骤展开。

---

## [1] SiglipVisionEmbeddings：像素 → Patch 向量

```
输入: pixel_values = (1, 3, 448, 448)
      ↑               ↑  ↑   ↑    ↑
                      B  C   H    W
```

### 1a. Patch Embedding (Conv2d)

```python
nn.Conv2d(in_channels=3, out_channels=1152, kernel_size=14, stride=14, padding=0)
```

```
 (1, 3,  448, 448)
      │
      ▼ Conv2d(k=14, s=14)
      │  H_out = (448-14)/14 + 1 = 32
      │  W_out = (448-14)/14 + 1 = 32
      │
 (1, 1152, 32, 32)
```

**为什么是 (1152, 32, 32)？**

| 维度 | 值 | 来源 |
|------|-----|------|
| 1152 | vision_config.hidden_size | SigLIP 的隐藏维度，每个 patch 被表示为一个 1152-dim 向量 |
| 32 | 448 / 14 | 图片高度方向切出 32 个 patch |
| 32 | 448 / 14 | 图片宽度方向切出 32 个 patch |

Conv2d 的 kernel_size=14 和 stride=14 意味着：每个 `(3, 14, 14)` 的像素块 → 被线性映射为一个 1152-dim 向量。这就是 **Patch Embedding** 的本质。

### 1b. Flatten + Transpose

```python
embeddings = patch_embeds.flatten(2).transpose(1, 2)
```

```
 (1, 1152, 32, 32)
      │
      ▼ flatten(2): 把最后两个空间维度展平
 (1, 1152, 1024)          # 32 × 32 = 1024
      │
      ▼ transpose(1, 2): 交换 dim 1 和 dim 2
 (1, 1024, 1152)
```

**为什么需要这个 transpose？**

Transformer 的输入格式要求是 `(Batch, Sequence, Hidden)`，而 Conv2d 输出是 `(Batch, Channel, Height, Width)`。Transpose 把 patch 序列从 channel 维度移到 sequence 维度。

```
(B, C, H, W)  →  (B, S, C)
 ↑通道优先           ↑序列优先 (Transformer 标准)
```

### 1c. 加上位置编码

```python
embeddings = embeddings + self.position_embedding(position_ids)
```

```
 (1, 1024, 1152)  +  (1, 1024, 1152)  →  (1, 1024, 1152)
```

**为什么需要位置编码？**

Self-Attention 本身是排列无关的——它不知道 patch[0] 在左上角、patch[1023] 在右下角。Position Embedding 把 2D 空间位置信息编码进去。MiniCPM-o 用的是 **NaViT 分桶 2D 位置编码**：不同尺寸的图片、不同的 patch grid 大小，都能用同一套 position embedding（通过分桶插值）。

---

## [2] SiglipEncoder ×26：Vision Transformer 主干

```python
for encoder_layer in self.layers:  # 26 层 (默认 27 层, drop_vision_last_layer=True 去掉最后一层)
    hidden_states = encoder_layer(hidden_states, attention_mask)
```

### 每一层的内部（shape 不变）

```
输入: (1, 1024, 1152)
  │
  ├─ PreNorm → Self-Attention
  │   │  q_proj:   (1, 1024, 1152) → (1, 1024, 1152)     ← 每个 patch 生成 query
  │   │  k_proj:   (1, 1024, 1152) → (1, 1024, 1152)     ← 每个 patch 生成 key
  │   │  v_proj:   (1, 1024, 1152) → (1, 1024, 1152)     ← 每个 patch 生成 value
  │   │
  │   │  拆成 multi-head:
  │   │  (1, 1024, 1152) → (1, 16, 1024, 72)
  │   │                       ↑   ↑    ↑     ↑
  │   │                     B  heads  seq  head_dim=1152/16=72
  │   │
  │   │  Attention: softmax(Q@K^T/√72) @ V
  │   │  attn_weights: (1, 16, 1024, 1024)  ← 1024 个 patch 互相关注
  │   │  attn_output:  (1, 16, 1024, 72)
  │   │
  │   │  合并 heads → (1, 1024, 1152)
  │   │  out_proj: (1, 1024, 1152) → (1, 1024, 1152)
  │   │
  │   └─ + residual: (1, 1024, 1152)
  │
  ├─ PreNorm → MLP
  │   │  fc1: (1, 1024, 1152) → (1, 1024, 4304)   ← 4x 扩展
  │   │  GELU()
  │   │  fc2: (1, 1024, 4304) → (1, 1024, 1152)   ← 压回原始维度
  │   │
  │   └─ + residual: (1, 1024, 1152)
  │
输出: (1, 1024, 1152)
```

**为什么 Self-Attention 不改变 shape？**

因为 Q/K/V 的投影都是 `Linear(1152, 1152)`，多头拆分只是 reshape，最后 out_proj 再合并回来。这是标准 Transformer 的设计原则：**每层的输入输出维度一致，方便堆叠和残差连接**。

**为什么 MLP 要先扩展到 4304 再压回来？**

这是 Transformer 的经典设计（expansion ratio = 4x）。在高维空间中非线性变换 (GELU) 可以学习更丰富的特征交互，低维瓶颈更容易过拟合。

**为什么是 26 层？**

原始 SigLIP 配置是 27 层 (`num_hidden_layers=27`)，但 MiniCPM-o 配置了 `drop_vision_last_layer=True`，所以去掉最后一层变成 26 层。这是 MiniCPM 团队的实证选择——去掉最后一层后下游任务效果更好，可能是因为最后一层特征过于任务特定（适合 SigLIP 的对比学习目标），不适合作为通用视觉特征。

---

## [3] post_layernorm：输出归一化

```
(1, 1024, 1152)
      │
      ▼ LayerNorm(1152)
(1, 1024, 1152)          ← vision features
```

**为什么最后一层要加 LayerNorm？**

26 层 Transformer 的残差累积会导致激活值分布偏移。最后的 LayerNorm 稳定输出分布，让下游模块（Resampler）收到的特征在数值上更稳定。这个是 Vision Transformer 的标准做法。

---

## [4] Resampler.kv_proj：维度对齐

```
 vision features: (1, 1024, 1152)
                          ↑
                     SigLIP hidden_size
      │
      ▼ Linear(1152 → 2560)
(1, 1024, 2560)
              ↑
          LLM hidden_size (= embed_dim = Qwen2 hidden_size)
```

**为什么需要这个投影？**

视觉编码器和语言模型是两个独立训练的模块，维度不同：

| 模块 | 隐藏维度 | 原因 |
|------|---------|------|
| SigLIP Vision | 1152 | 视觉预训练时定下的架构参数 |
| Qwen2 LLM | 2560 | 语言模型预训练时定下的架构参数 |

没有这个 Linear 投影，1152-dim 的视觉特征没法塞进 2560-dim 的 LLM embedding 空间。`kv_proj` 就是这两个模型之间的「翻译层」。

**为什么要投影到恰好 2560？**

LLM 的 input embedding table 输出也是 2560-dim。投影后视觉 token 和文本 token 才能在同一向量空间里拼接、一起喂给 LLM。

---

## [5] Resampler CrossAttention：1024 → 64 的压缩

这是整个流程中最关键的一步。

### 5a. 准备 Q, K, V

```
Q (learnable query): (64, 2560)
                      ↑    ↑
                 query_num embed_dim

K (= vision + 2D pos): (1024, 2560)
                         ↑
                    N_patches

V (= vision, 无 pos):  (1024, 2560)
```

### 5b. Cross Attention 计算

```
attn_weights = softmax( Q @ K^T / √2560 )

  Q:   (64, 2560)           K^T: (2560, 1024)       attn: (64, 1024)
  ↑ 64 个"问题"              ↑ 每个 patch "是什么+在哪"    ↑ query[0] 重点关注 patch[3], patch[17]...
                                                         query[1] 重点关注 patch[0], patch[5]...
                                                         ...

attn_output = attn @ V

  attn: (64, 1024)         V: (1024, 2560)          output: (64, 2560)
  ↑ 注意力矩阵              ↑ 每个 patch 的视觉信息       ↑ query[0] 读到的 = Σ attn[0][j] × V[j]
                                                         query[1] 读到的 = Σ attn[1][j] × V[j]
```

### 5c. 后处理

```
(64, 2560)
    │
    ▼ LayerNorm
    │
    ▼ @ proj (2560×2560 可学习矩阵)
(64, 2560)                ← image embeddings
```

**为什么是 64 个 query？**

64 = `config.query_num`，是 MiniCPM 团队在训练时确定的超参数。它需要：

- **足够多**：64 个向量足以编码一张图的语义信息（物体、颜色、空间关系等）
- **足够少**：每多一个 image token，LLM 的 self-attention 复杂度就 O(N²) 增加（因为 sequence 变长了）

64 是一个经验上的 sweet spot。相比原始 1024 个 vision token，压缩比是 **16:1**，LLM 处理的 sequence 长度大大缩短。

**为什么 K 要加 2D 位置编码？**

```
K = vision_feature + 2D position
V = vision_feature               ← 纯内容, 不加位置
```

Cross Attention 里：**K 决定「关注哪」，V 决定「读什么」**。

- K 有位置 → query 能学习「左上角的物体是什么」「中心的物体是什么」
- V 无位置 → 被加权求和时只提供内容，不引入位置偏差

如果 K 也不加位置编码，所有 patch 对 query 来说就都是无序的一堆向量，完全丢失了空间信息。

**为什么 proj 是 `nn.Parameter` 而不是 `nn.Linear`？**

```python
self.proj = nn.Parameter((embed_dim ** -0.5) * torch.randn(embed_dim, embed_dim))
# vs
# self.proj = nn.Linear(embed_dim, embed_dim)
```

用 `nn.Parameter` 存储一个矩阵而不是 `nn.Linear`，纯粹为了**省一个 bias 参数**和初始化的灵活性。功能上等价于 `nn.Linear(2560, 2560, bias=False)`。初始化用 `randn / √2560` 保证输出方差不会爆炸。

---

## [6] 进入 LLM：多模态 Embedding 合并

### 6a. 文本 Embedding

```python
inputs_embeds = self.llm.get_input_embeddings(input_ids)
```

```
input_ids:    [128244, 128244, ..., 128244,  101, 102, 103, ...]
               ← 64 个 placeholder token →    ← "描述这张图片" →

inputs_embeds: (1, 64+N, 2560)
                   ↑   ↑   ↑
                  图片 文本 统一维度
```

64 个 placeholder 的 embedding 暂时是 `[unk]` token 的 embedding，后面会被替换。

### 6b. Merge：用图片特征替换 Placeholder

```python
inputs_embeds = merge_multimodal_embeddings(
    input_ids, inputs_embeds, multimodal_embeddings, [128244]
)
```

```
  (1, 64+N, 2560)
  位置 0..63 的 [unk] embedding 被替换为 Resampler 输出的 64 个 image embedding
  位置 64..  保持不变 (文本 token embedding)

结果: (1, 64+N, 2560)
      前 64 个: 从图片提取的视觉表示
      后 N  个: 从词表查出的文本表示
      维度统一: 全部 2560-dim
```

**为什么合并后维度不变？**

这就是 `kv_proj` 把视觉特征投影到 2560 的原因——视觉和文本必须在**同一个向量空间**里，LLM 才能统一处理。否则 LLM 的 self-attention 没法对两个不同维度的向量计算内积。

---

## Shape 收缩全景图

```
                 token 数量                 每个 token 的维度
                 ────────                  ──────────────

原始图片:       (3, 448, 448)             ← 像素空间, 共 602112 个值
    │                                           ↑ 3×448×448
    ▼ reshape + Conv2d
Patch:          1024 个 patch              1152-dim
    │                                           ↑ vision_config.hidden_size
    ▼ 26 层 Siglip Encoder (shape 不变)
Vision Feature: 1024 个 token               1152-dim
    │
    │  ┌─ kv_proj: 1152 → 2560  ———————— 维度对齐 ——→ 2560-dim
    │  └─ CrossAttention: 1024 → 64 —— token 压缩 (16:1)
    ▼
Image Embed:    64 个 token                 2560-dim
    │                                           ↑ LLM hidden_size
    ▼ merge with text
LLM Input:      64 + N 个 token             2560-dim
    │    (image + text)                      (统一维度)
    ▼ Qwen Decoder (shape 不变)
Hidden States:  64 + N 个 token             2560-dim
    │
    ▼ lm_head: 2560 → vocab_size
Logits:         64 + N 个 token             vocab_size-dim
```

**两条压缩线：**
1. **Token 数量**：原始图片像素 → 1024 patches (Vision Transformer) → 64 queries (Resampler) → 图片被压缩为 64 个语义 token
2. **维度**：像素的 3 通道 → 1152 (SigLIP hidden) → 2560 (LLM hidden) → vocab_size (logits)
