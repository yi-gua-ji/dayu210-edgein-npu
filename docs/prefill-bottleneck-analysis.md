# 为什么 prefill 这么慢、NPU 利用率只有 ~5%？（2026-12-23）

## 先算清「5%」这个数字怎么来的

- 模型 Thinker 主干约 2B 参数，W8A8，每 token 前向约 \(2 \times 2\text{B} = 4\) GFLOP（乘加各一次）
- 实测 prefill 吞吐约 64～70 tok/s（337 tok / 5.262 s = 64.0 tok/s）
- 有效算力 = \(64 \times 4 = 256\) GFLOP/s ≈ **0.26 TOPS**
- RK3588 NPU 峰值 6 TOPS INT8 → \(0.26 / 6 \approx 4.3\%\)，即常说的「约 5%」

注意这是**相对 NPU 峰值算力的端到端有效利用率**，不是单个 GEMM 算子的利用率。

## 实测 prefill 耗时模型

用四组实测数据拟合 \(t(n) = a + b \cdot n\)：

| prefill tokens | 实测耗时 | 每 token |
|---:|---:|---:|
| 337（首轮 JOINT） | 5262 ms | 15.6 ms |
| 80（同画面 KV 复用） | 1800 ms | 22.5 ms |
| 22（FOLLOW） | 539 ms | 24.5 ms |
| 16（FOLLOW） | 539 ms | 33.7 ms |

线性拟合：\(b \approx 14.7\) ms/token，\(a \approx 300\) ms 固定启动开销。
即 **prefill ≈ 0.3 s + 14.7 ms × token 数**。

按纯 GEMM 理论，4 GFLOP/token 在 6 TOPS 上只需 **0.67 ms/token**；实测 14.7 ms/token 慢了约 **22 倍**。

## 根因：Thinker 是 75% 混合线性注意力（GatedDeltaNet）

`bf16/config.json` 的 `thinker_config.text_config` 实测结构：

| 项 | 值 |
|---|---|
| `num_hidden_layers` | 24 |
| `layer_types` | **18 层 `linear_attention` + 6 层 `full_attention`**（`full_attention_interval=4`） |
| `hidden_size` / `intermediate_size` | 2048 / 6144 |
| `num_attention_heads` / `num_key_value_heads` | 8 / 2（GQA） |
| linear_attn | 16 key heads × 128 + 16 value heads × 128，conv kernel 4 |

18/24 = **75% 的层是 GatedDeltaNet 线性注意力**，其计算与标准 Transformer 的 GEMM 完全不同：

1. **chunk-wise 状态递推（scan）**：序列按 chunk 切分（典型 64 token），每 chunk 内要做下三角矩阵求逆（`solve_tril`）、状态累积、递推传递。这些操作**严格序列依赖、无法并行**，且作用在 64×128 这类小矩阵上。
2. **短卷积 + 多路门控**：`conv1d(kernel=4)`、`in_proj_a/b/qkv` 的逐元素门控与归一化，算子碎、中间激活多。
3. **NPU 硬件特性不匹配**：RK3588 三核 NPU 针对大 tile 的 INT8 GEMM 优化（视觉编码 1024 patch 的 ViT 就跑得很顺：3.2 s 内 NPU 占 99.04%、CPU 仅 0.96%）。GatedDeltaNet 的小矩阵递推算子无法填满 MAC 阵列，大量时间消耗在算子调度、中间结果写回 DDR、核间同步上。
4. **RKLLM 1.3.1 的 kernel 覆盖**：该版本主要面向 Qwen2.5/Qwen3 dense 架构，对 Qwen3.5 的 hybrid linear attention 缺少专用融合算子，只能拆成大量细粒度算子执行。

## 对照证据：硬件本身没瓶颈

| 负载 | 执行路径 | NPU 占用 | 吞吐/耗时 |
|---|---|---|---|
| 视觉编码（ViT，24 层标准 MHA，1024 patch） | RKNN FP16 | **NPU 99.04% / CPU 0.96%** | 3.21 s |
| Thinker prefill（24 层 hybrid，337 tok） | RKLLM W8A8 | 有效算力 0.26 TOPS ≈ **4.3%** | 5.26 s |

同一块 NPU、同一套驱动：规整矩阵运算能跑满，瓶颈出在 **Thinker 的 hybrid linear attention 结构与 RKLLM kernel 的匹配度**，不是硬件故障、也不是 CPU 回退或 DDR 带宽（定频实验已排除）。

## 为什么 5% 仍可能「看起来还能接受」

- 首轮 337 tok 里 256 tok 是视觉 token，prefill 5.26 s 占首轮 9.91 s 的 53%
- 用 KV 复用把 337 tok 降到 16～22 tok 后，prefill 降到 0.54 s，端到端 0.84 s
- 用 PREFILL 把视觉 token 挪到用户开口前，音频轮只剩 ~80 tok，端到端约 3.2 s
- 这些都是**绕开而非提升** 5% 利用率：减少进入 prefill 的 token 数

## 可行动结论

1. **继续减 token 是最有效路线**：KV 复用、4s 音频窗口、PREFILL 预热、384 视觉档（144 token，prefill 省 112 tok ≈ 1.6 s，视觉编码 3.21→1.43 s）。
2. **升级 rkllm-runtime / toolkit 值得一试**：若新版增加 GatedDeltaNet 融合算子，prefill 吞吐可能显著提升，且有望同时缓解 P0-D 死锁（需回归验证 5/5）。
3. **不建议为 5% 自研执行层**：这是数周级投入（P3），当前用交互优化已把感知延迟从 ~10 s 降到 3.2 s，ROI 更高。
