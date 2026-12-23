# E2b：W8A8 子图 + OpenMP/NEON SiLU —— 自研提速成立（2026-12-23）

## 实现

- `src/e2_export_w8a8.py`：用 PyTorch 第 0 层真实激活（8×64 token 的 embedding 与 SiLU*up）做校准，导出 4 个 W8A8 RKNN 子图 + 8 个参考输出向量
- `src/e2_layer_bench.c`：
  - 按 `rknn_tensor_attr.qnt_type` 正确编解码 INT8：非对称量化 `q=(x/scale)+zp` / `x=(q-zp)*scale`，DFP 量化用 `2^{-fl}`
  - 逐 output index 独立分配内存并写 `.bin` 供 host 全向量 cosine 校验
  - SiLU 从 pthread 每次创建（8.7 ms）改为 OpenMP 线程池 + `-O3 -ffast-math -march=armv8-a+simd` 自动 NEON 向量化（2.2 ms）

## 精度（全向量 cosine，板端 W8A8 vs PyTorch BF16）

| 输出 | cosine | norm（板端 / 参考） |
|---|---:|---|
| attn_in_a | 0.999663 | 1.09388 / 1.09275 |
| attn_in_b | 0.999906 | 0.75070 / 0.75041 |
| attn_in_qkv | 0.997041 | 10.19113 / 10.16636 |
| attn_in_z | 0.999441 | 4.43519 / 4.43317 |
| mlp_up_gate | 0.999312 | 4.32417 / 4.32106 |
| mlp_up_up | 0.999038 | 3.49877 / 3.49533 |
| mlp_down | 0.974403 | 0.00496 / 0.00484 |
| attn_out | 0.999008 | 3.03031 / 3.02715 |

全部通过；`mlp_down` 最低 0.974 是因激活量极小（norm 0.0048），绝对误差可忽略。

## 性能（M=64，单层，三核 NPU）

| 阶段 | FP16（E2a） | W8A8 + OpenMP（E2b） | 加速 |
|---|---:|---:|---:|
| attn_in（4 GEMM） | 6.434 ms | 3.150 ms | 2.04× |
| mlp_up（2 GEMM） | 8.513 ms | 4.809 ms | 1.77× |
| SiLU*up（CPU） | 8.723 ms（pthread） | **2.199 ms**（OpenMP/NEON） | 3.97× |
| mlp_down（1 GEMM） | 9.776 ms | 3.544 ms | 2.76× |
| attn_out（1 GEMM） | 1.745 ms | 0.921 ms | 1.89× |
| **单层合计** | **35.191 ms** | **14.623 ms** | **2.41×** |

折算 **0.2285 ms/token/层**，24 层线性外推 ≈ **5.48 ms/token ≈ 182 tok/s**。

## 关键结论：E2a 的悲观判断被推翻

- E2a（FP16）外推 81 tok/s 与 RKLLM 89.5 tok/s 接近，曾以为自研提速空间有限；
- E2b 用 W8A8 兑现了 E1 的硬件能力（单 GEMM W8A8 0.964 vs FP16 0.403 TOPS），叠加 NEON SiLU 优化后**外推 182 tok/s，约为 RKLLM 的 2.0 倍**。
- 因此「自研 runtime 为提速」有实打实的数据支撑，值得继续推进 E3/E4/E5；同时 E6（访问隐藏层特征打通 Talker/全双工）仍是确定价值。

## 预算与风险（外推 → 实装的缺口）

上述 182 tok/s 是仅第 0 层 GEMM + SiLU 的线性外推，完整 24 层还需加入：
- 2×LayerNorm/层、残差加、RoPE（CPU，小）
- **18 层 GatedDeltaNet 状态递推 + 6 层 full_attention SDPA**（E3/E4，主要未知开销）
- 24 个 rknn context 的加载与调度、KV cache 管理

预算：若 GatedDeltaNet 递推能控制在 ≤5 ms/token，全模型仍可显著超过 RKLLM 89.5 tok/s。

## 工程坑记录

- W8A8 子图输入/输出为 `RKNN_TENSOR_INT8` + `RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC`；`rknn_tensor_attr.scale` 是 **float 标量**（不是数组），必须配合 `zp` 使用；只乘 scale 不减 zp 会导致 cosine 掉到 0.02~0.68。
- 每次调用创建 pthread 反而比单线程慢（8.7 vs 7.1 ms）；OpenMP 线程池 + NEON 自动向量化降到 2.2 ms。
