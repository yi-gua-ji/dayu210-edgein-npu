# E4b-M256：24 层 M=256 批量 prefill 完整验证（2026-12-24）

## 结论

**M=256 批量 prefill 在完整 24 层模型上没有带来吞吐收益（≈100 tok/s vs M=64 的 ≈104 tok/s），但验证了精确跨 chunk GDN 状态递推与 NEON INT8 编解码的正确性。**

## 精度与性能（W8A8，4 线程，3 核 NPU）

| 配置 | 逐层 cos 平均 | `cos_final` | 64/256 token 耗时 | 吞吐 |
|---|---:|---:|---:|---:|
| M=64（E3b 基线） | 0.9485 | 0.9415 | 624.7 ms / 64 | 102.4 tok/s |
| M=64（本轮，NEON 编解码） | 0.9268 | 0.9153～0.9287 | 611.7 ms / 64 | **104.6 tok/s** |
| M=256（零状态分块） | 0.8511 | 0.8358 | 2201.6 ms / 256 | 116.3 tok/s |
| M=256（精确状态递推） | 0.938～0.950 | **0.9287～0.9416** | 2542～2562 ms / 256 | **≈100 tok/s** |

M=256 三次连续运行 `cos_final` 0.9335 / 0.9416 / 0.9287，L00 恒为 0.982562；无状态发散，但深层存在轻微运行间波动（RKNN 累加顺序 / OpenMP 调度在 24 层链式传播中放大）。

## 为什么探针的 +41% 没有兑现

探针（单层 4 子图，M=64→256）显示 NPU GEMM 4131→5834 tok/s（+41%），但完整 24 层 M=256 稳态（L13）分解如下：

| 阶段 | M=64 | M=256 | 倍率 |
|---|---:|---:|---:|
| NPU `qkv+o+up+down` | 18.96 ms | 61.17 ms | 3.23×（4× token → 效率 0.80×） |
| CPU GDN 状态递推 + Norm/SiLU | 5.31 ms | 46.06 ms | **8.7×** |
| CPU full SDPA | 1.60 ms | 25.24 ms | **15.8×**（O(M²)） |
| linear 层合计 | 24.7 ms | 109.5 ms | 4.4× |
| full 层合计 | 19.2 ms | 82.0 ms | 4.3× |

三点原因：
1. **GDN 跨 chunk 状态递推 CPU 成本随 M 线性放大**（5.3→46 ms/linear 层），18 层多花约 730 ms；这是为修复零状态分块精度（cos_final 0.836→0.93+）必须付出的代价。
2. **full_attention 的朴素因果 SDPA 是 O(M²)**（1.6→25 ms/full 层），需 FlashAttention 分块才能压住。
3. **24 层持续负载下 NPU 未达到探针的 +41%**：单层探针 43.9 ms vs 完整模型 61.2 ms（1.39× 差距），推测为持续负载下的 DVFS/热节流与 96 上下文调度开销，抵消了批量收益。

## 本轮保留的有效改进

1. **精确跨 chunk GDN 状态递推**（`src/e4b_model.c`）：按 `torch_chunk_gated_delta_rule` 实现 `k_cumdecay`、`v_new = v_tilde - k_cumdecay@S`、`attn_inter = (q*exp(g))@S`、`S_new = S*exp(g_last) + (k*exp(g_last-g))^T @ v_new`，分块 `core_pre` 与 PyTorch cosine 0.9993～0.9997。
2. **NEON INT8 量化/反量化**（`neon_quant8` / `neon_dequant8`，8 路并行）：M=256 每层约 580 万元素反量化，明显降低 CPU 开销。
3. **ARM 内建函数坑**：`vrndq_f32` 实为 `btrunc`（向零截断），`vcvtq_s32_f32` 亦截断；带系统性 0.5 LSB 偏置，24 层累积后 `cos_final` 从 0.94 掉到 0.55。正确选择是 **`vrndaq_f32`**（`round`，半数远离零，与标量 `roundf` 一致），自检 0/64 差异。

## 后续方向

- M=64 仍是当前最优 prefill 批量（≈104 tok/s）；若要在 M=256 兑现 212 tok/s 外推，需先把 GDN 状态递推压到 ≤10 ms/层（NEON 手写 GEMM 或 ONNX 子图下沉 NPU）并引入 FlashAttention 分块 SDPA。
- 转向 **E4b+**：`lm_head` W8A8、解码路径（M=1）、持续自回归服务；以及 **E6** 隐藏层特征访问与全双工。
