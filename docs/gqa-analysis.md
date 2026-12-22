# P0-A：视觉编码器 GQA 核查（结论：无 GQA，无需优化）

> 2026-12-18 初版分析基于"原生 Q16/KV4 GQA 被展开"的错误前提，已按原始权重核查结果修订。
> **最终结论：视觉塔原生就是标准 MHA（Q/K/V 各 16 头），不存在 GQA 展开问题，此项无需优化。**

## 1. 核查方法

直接读取原始模型权重 `model-lm-0.safetensors`，检查全部 24 层视觉 Attention：

| 检查项 | 实际结果 |
|---|---|
| Vision hidden_size | 1024 |
| Attention Heads | 16 |
| 原始 QKV 权重 | `[3072, 1024]` |
| RKNN QKV 权重 | `[3072, 1024, 1, 1]` |
| 24 层权重一致性 | 全部一致 |
| 每层 48 个 64 维权重块 | 全部互不相同 |

## 2. 结论与推理

1. **原始权重在导出前就是 3072 维 QKV 投影**（= 16 头 × 192 = Q/K/V 各 16 头 × 64），
   不是"4 头 KV 被 repeat 到 16 头"的结果。若原生是 Q16/KV4 的 GQA，投影维度应为 1536。
2. 因此 `export_vision_onnx.py` 中的 `_sdpa_no_gqa` 兼容补丁**在视觉模型上没有触发**
   （`enable_gqa` 为假或 Q/K/V 头数本来就相同），它只是一条防御性代码路径。
3. 逐算子报告中每层两个 `Slice_*_concat_2gather_2conv` 算子，更可能来自 **RoPE 的维度重排**
   （Q/K 按 head 切分后旋转），而非 GQA 展开——因为权重从头到尾没有 4→16 的复制痕迹。
4. 初版给出的"114ms / 3.7% 收益"和"混合量化收益是 GQA 的 9 倍"**均无依据，予以撤回**。

## 3. 为什么不优化 GQA 的结论仍然成立

结论不变，但理由变了：**不是"展开收益太小不值得做"，而是根本没有 GQA 可优化。**

真正值得优化的方向（按收益排序，来自逐算子报告）：

| 方向 | 当前耗时 | 优先级 |
|---|---:|---|
| Thinker Prefill | 6445ms | P0 |
| Vision Attention（exSDPAttention，标准 MHA 全局注意力） | 1433ms | P1 |
| Vision 三类 Conv（ConvAdd/Conv/ConvExGelu） | 1299ms | P1 |
| Audio Encoder | 590ms | P2 |
| Vision CPU 算子 | 29ms | 暂不处理 |

## 4. 附带修正

- 视觉 Attention 的平方增长（256→512 矩阵 16×）来自**标准全局 MHA**，
  与 GQA 无关；降本路径是混合量化、Token 压缩或窗口注意力。
- 如果将来做自研 Transformer 执行层，KV cache 大小由 16 头决定（而非 4 头），
  这一点需在容量规划中按实测值计算。

## 5. 复现方法

- 权重核查：用 `safetensors.safe_open` 读取 `model-lm-0.safetensors`，
  过滤前缀 `thinker.model.visual.`，检查 `attn.qkv.weight` 形状与 24 层一致性。
- 逐算子数据：`docs/vision512-perf.txt`，grep `exSDPAttention` / `qkv/Gemm` / `gather_2conv`。
