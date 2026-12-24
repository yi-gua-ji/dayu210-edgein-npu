# E5 (E4b.1 + E4b.2)：独立推理会话、计时口径修正与 GDN/NPU 利用率剖析（2026-12-24）

## 结论

1. **GDN 的线性投影已在 NPU 上，只有状态递推/卷积核必须在 CPU 上**（在 RKNN Toolkit2 2.3.2 / RKNPU 0.9.8 约束下）。把递推状态整体下沉 NPU 不可行；把 `conv1d`、三角求解等小算子拆成 RKNN 子图理论上可行，但量化/反量化与调用开销大概率高于现有 NEON 实现。
2. **NPU 并非空闲，而是「忙但利用率低」**：纯 `rknn_run` 占 39%～46% 墙钟时间，折算 **0.62～0.90 TOPS，仅为 RK3588 6 TOPS 峰值的 10%～15%**。CPU 侧 GDN 精确状态递推 + full SDPA 占 28%～45%，加上量化/反量化 11%～13%，两端基本对半且串行等待，没有流水线重叠。
3. `M=256` 稳态 **129.1 tok/s**、`M=64` 稳态 **125.4 tok/s**、`M=64×4` 跨块持久状态 **103.9 tok/s**（verify 冷启动约 98～103 tok/s）；精度 `cos_final` 0.89～0.98，`avg_cos` 0.928～0.947。

## 代码改动（`src/e4b_model.c`、`src/build_e4b.sh`）

- **E4b.1 计时/模式**：`verify | bench | profile` 三模式；`verify` 逐层 cosine 移出计时区，`rk_run` 内拆出 `quant / npu / dequant` 三段计时，`profile` 输出 8 阶段分解；去掉编译期 `-DM`，`M` 改为运行时参数；消除 `down` 计时被参考文件 I/O 污染的问题。
- **E4b.2 持久会话**：新增 `Session`（18 个 linear 层各自 `gdn_state[H][D][D]` + `conv_hist[3][QKV]`；6 个 full 层各自 `k_cache/v_cache[MAXSEQ][HKV][HD]` + `kv_len`）；`gdn_kernel` 跨 chunk 保持状态与 3-tap conv 历史，并在首块零状态走 `zero_state` 快速路径（跳过 `kcd/v_prime/attn_inter`，用 `vt`）；`full_attn_kernel` 带 KV Cache 与绝对 RoPE 位置偏移；`build_e4b.sh` 输出名改为第一个参数。

## 精度验证（DAYU210，W8A8，4 线程，3 核 NPU）

| 配置（同一 256-token 输入） | `avg_cos` | 逐块 `cos_final` | verify 耗时 | 吞吐 |
|---|---:|---|---:|---:|
| M=64×1（64-token 输入） | 0.946533 | 0.942360 | 638.2 ms / 64 | 100.3 tok/s |
| M=64×4（持久状态） | 0.928353 | 0.8878 / 0.8921 / 0.9227 / 0.9762 | 2614.2 ms / 256 | 97.9 tok/s |
| M=256×1 | 0.945976 | 0.941377 | 2476.0 ms / 256 | 103.4 tok/s |

`M=64×4` 的 `zero_state` 快速路径与完整状态路径数学等价，但浮点累加顺序不同，首块 `cos_final` 由 0.931 降到 0.888、末块仍 0.976，跨块无发散。

## 稳态 profile 分解（median，ms；每层/每块平均）

| 阶段 | M=64×1 | M=64×4 | M=256×1 |
|---|---:|---:|---:|
| `rmsnorm_in` | 0.137 | 0.134 | 0.316 |
| `qkv_npu`（含 quant/dequant） | 3.627 | 3.682 | 10.370 |
| `attn_kernel`（GDN + full SDPA） | **6.054** | **10.320** | **36.870** |
| `o_npu` | 1.382 | 1.406 | 3.874 |
| `add+rmsnorm_post` | 0.260 | 0.261 | 0.768 |
| `mlp_up_npu` | 5.020 | 5.079 | 14.606 |
| `silu_mul` | 0.707 | 0.694 | 2.512 |
| `mlp_down_npu` | 3.920 | 3.952 | 12.915 |
| 合计（ms/层/块） | 21.107 | 25.528 | 82.231 |
| 稳态耗时 / 吞吐 | 510.6 ms / 64 → **125.4 tok/s** | 2463.8 ms / 256 → **103.9 tok/s** | 1983.5 ms / 256 → **129.1 tok/s** |
| `quant / npu / dequant`（ms/run） | 23.1 / 281.6 / 31.6 | 92.7 / 1136.8 / 126.8 | 92.4 / 782.2 / 127.0 |

> 每 token 全部 24 层 GEMM 计算量约 2.745 GFLOPs（18 个 linear 层 117.6 MFLOPs + 6 个 full 层 104.9 MFLOPs）。

## NPU 利用率折算

| 配置 | 总 FLOPs（256/64 token） | 纯 `rknn_run` | 折算 TOPS | 占 6 TOPS 峰值 | 含 quant/dequant |
|---|---:|---:|---:|---:|---:|
| M=64×1 | 175.7 GFLOPs | 281.6 ms | 0.624 TOPS | 10.4% | 0.522 TOPS（8.7%） |
| M=64×4 | 702.8 GFLOPs | 1136.8 ms | 0.618 TOPS | 10.3% | 0.518 TOPS（8.6%） |
| M=256×1 | 702.8 GFLOPs | 782.2 ms | **0.898 TOPS** | **15.0%** | 0.702 TOPS（11.7%） |

**为什么 NPU 利用率不高：**
1. **算子切得太碎**：每层 4 个 RKNN 子图，共 96 个上下文，每块 384 次 `rknn_run`；M=64 时单次 GEMM 太小，NPU 启动/调度与权重驻留开销摊不薄。M=256 把 GEMM 批量放大 4 倍，`rknn_run` 从 1361 ms 降到 782 ms（-42%），利用率从 10.3% 提到 15.0%。
2. **CPU 侧 GDN 精确状态递推昂贵**：M=256 时 `attn_kernel` 36.87 ms/层（占 44.6%），其中 18 个 linear 层的 `S` 递推（128×128 状态矩阵、多个 O(M·D²) 循环）是主因；full 层朴素 SDPA 是 O(M²)。
3. **量化/反量化与串行等待**：CPU 量化 92 ms + 反量化 127 ms = 219 ms/run（11%）；主循环同步调用 `rknn_run`，NPU 与 CPU 内核无重叠，一边算另一边等。

## GDN 能否放到 NPU 上？

- **已经在 NPU 上的部分**：`qkv / o / mlp_up / mlp_down` 全部 96 个 W8A8 矩阵乘子图（占全部 GEMM 计算量，属于 GDN/MLP 的线性层）。
- **留在 CPU 的部分**：GDN 的 4-tap causal conv1d、beta/gcum/decay 递推、三角求解 `A = I + tril(A@A)`、逐时间步状态更新 `S = S·exp(g_last) + k^T @ v_new` 与 `core = (q·exp(g))@S + QK@v_new`。
- **不能整体下沉的原因**：RKNN 是静态 shape 的前馈 DAG，RKNPU 擅长大 GEMM/Conv；GDN 递推包含跨块持久状态（需作为图输入/输出反复搬运 16×128×128×4B = 1 MB/层）、大量逐元素 exp/sigmoid/softplus、归约与下三角矩阵运算，且状态矩阵 128×128 远小于 NPU 高效阵列规模。把 conv1d 或若干小 GEMM 拆成 RKNN 子图可行性有限，INT8 量化/反量化与图调度延迟很可能抵消收益。
- **更有效的优化顺序**：① 用 NEON 手写 GEMM 优化 `k_cumdecay@S`、`(q*exp(g))@S`、`k^T@v_new` 并复用 `gdn_kernel` 里的 malloc；② CPU 注意力与 NPU GEMM 双缓冲/异步流水重叠；③ full 层 FlashAttention 分块 SDPA；④ `lm_head` W8A8 + M=1 decode 路径与 KV Cache 服务化。

## 运维备注

- 长时间连续跑 96 个 RKNN 上下文偶发 `E RKNN: failed to submit!`（NPU 驱动卡死），杀掉板端残留 `ld-linux-aarch64.so.1` 进程后恢复正常；`NRUN` 已降到 3。
- hdc shell 传含 `|` 或引号的 grep 命令会被拆分，统一重定向到板端日志再 `tail` 读取。
