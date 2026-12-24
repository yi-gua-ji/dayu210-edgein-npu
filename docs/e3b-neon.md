# E3b：GatedDeltaNet / 注意力 CPU 内核 NEON 优化（2026-12-24）

## 改动（全部在 `src/e4b_model.c`）

1. **NEON 向量化 `exp2 / sigmoid / silu`**（5 次多项式逼近 2^f，f∈[-0.5,0.5]，两次 Newton-Raphson 求倒数），替代标量 `exp2f`：
   - conv1d(k=4)+SiLU（393k 元素/层）
   - MLP `SiLU(gate)*up`（393k 元素/层）
   - GDN 末端 `RMSNormGated`（131k 元素/层）
   - full_attention 的 `*sigmoid(gate)` 与 SDPA softmax
2. **conv1d 权重预转置为 NEON `[c4*4+tap]` 布局**，每条通道按 4 宽 `vfmaq_f32` 累加，消除标量跨步访存。
3. **chunk delta rule 循环换序**：`vt = A @ v_beta` 与 `core = QK @ v_tilde` 由 j 内层跨步（stride 128 float）改为 j 外层、d 内层连续 `vfmaq_f32`；`QK` 点积用 `vaddvq_f32` 横向求和。
4. `decay` 的 `expf` 改为 `fast_exp`。

## 精度与性能（W8A8，M=64，4 线程，24 层）

| 指标 | 基线（E4b） | E3b | 变化 |
|---|---:|---:|---:|
| 逐层 cosine 平均 | 0.948417 | 0.948518 | +0.0001 |
| `cos_final` | 0.941094 | 0.941486 | +0.0004 |
| 全模型总耗时（含 96 次加载） | 738.1 ms | **624.7 ms** | **-15.4%** |
| 64 token 吞吐 | 86.7 tok/s | **102.4 tok/s** | +18% |
| L13 linear GDN 内核 | 6.41 ms | 5.18 ms | -19% |
| L13 linear MLP SiLU | 1.54 ms | 0.77 ms | -50% |
| L15 full 注意力内核 | 3.13 ms | 1.60 ms | -49% |

稳态（L13～L23）：linear 26.7 ms/层、full 21.1 ms/层 → 18×26.7 + 6×21.1 = 607.2 ms → **≈105 tok/s**（RKLLM 89.5 tok/s 的 1.18 倍）。

## 关键发现：真正瓶颈已转移到 NPU GEMM

E3b 优化后各阶段耗时占比（稳态 linear 层 26.7 ms）：

| 阶段 | 耗时 | 占比 |
|---|---:|---:|
| NPU `qkv` | 5.41 ms | 20% |
| NPU `o` | 2.06 ms | 8% |
| NPU `mlp_up` | 7.52 ms | 28% |
| NPU `mlp_down` | 6.04 ms | 23% |
| **NPU GEMM 合计** | **21.03 ms** | **79%** |
| CPU GDN + RMSNorm + SiLU | 5.7 ms | 21% |

full 层 NPU GEMM 占 18.83 / 21.1 ms = **89%**。线性层 7.78 GFLOP / 21.03 ms ≈ **0.370 TOPS**，而 E1 单 GEMM 微基准在 M=64 时可达 0.673 TOPS、M=256 峰值 0.964 TOPS。也就是说子图 W8A8 只发挥了 M=64 硬件能力的约 55%，主要受限于固定 M=64 的小 batch 和拆分后的多输出 MatMul。

**下一步最高杠杆不是继续优化 CPU 内核，而是提升 prefill 的 token 批量（M=128/256）或融合/拼接 gate+up 权重**，把 NPU 利用率从 0.37 TOPS 推向 0.7～0.96 TOPS；之后再补 `lm_head`、跨 chunk 状态、KV cache 与 E6 隐藏层特征。
