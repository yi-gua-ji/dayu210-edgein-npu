# E1：RK3588 NPU MatMul 峰值微基准（2026-12-23）

## 目的

回答「RK3588 实际能提供多少矩阵计算吞吐量」，为 prefill 5% 利用率的分析提供硬件基线。
不依赖 RKLLM，直接构造单一 `MatMul(A[M,2048], W[2048,6144])`（对应 Thinker FFN 单个投影规模），
在板端用 librknnrt 2.3.2 三核 NPU 实测。

## 方法

- `src/e1_gen.py`：生成 M=64/128/256/512 的 ONNX，分别转 RKNN FP16 与 W8A8（4 样本校准）
- `src/matmul_bench.c`：显式 glibc loader 启动，`rknn_set_core_mask(RKNN_NPU_CORE_0_1_2)`，3 次预热 + 20 次计时
- 板端命令：`./lib/ld-linux-aarch64.so.1 --library-path /data/local/tmp/rkllm-npu/lib ./e1/matmul_bench ./e1/matmul_<M>_<dtype>.rknn 20 <M> 2048 6144`

## 实测结果

| M | FP16 耗时 / TOPS | W8A8 耗时 / TOPS |
|---:|---|---|
| 64 | 4.361 ms / 0.369 TOPS | 2.394 ms / 0.673 TOPS |
| 128 | 8.000 ms / 0.403 TOPS | 4.011 ms / 0.803 TOPS |
| **256** | 20.418 ms / 0.316 TOPS | **6.681 ms / 0.964 TOPS** |
| 512 | 39.819 ms / 0.324 TOPS | 17.173 ms / 0.750 TOPS |

（RK3588 理论峰值：INT8 6 TOPS、FP16 3 TOPS；实测单 GEMM 峰值约为 INT8 峰值的 16%、FP16 峰值的 13%。）

## 关键结论

1. **RK3588 规则 GEMM 的 W8A8 实测上限约 0.96 TOPS**，是 RKLLM 整模型 prefill 有效算力 0.26 TOPS 的 **3.7 倍**。
   因此「5% 利用率」不是硬件上限，也不是 W8A8 GEMM 的能力上限。
2. **用 4 GFLOP/token 粗估的 5% 确实偏低估风险高**：若全按 0.964 TOPS 计算，4 GFLOP/token 只需 ~4.1 ms/token（244 tok/s），
   而实际 14.7 ms/token（64 tok/s）。即使扣除小 GEMM、RoPE/Norm/KV 写入等开销，仍有**数倍优化空间**。
3. **M=512 效率反而下降**（0.964→0.750 TOPS），说明超过一定 tile 尺寸后 NPU SRAM 分块效率下降；
   prefill 过长上下文未必线性划算。
4. **FP16 在 M≥256 时明显低于 W8A8**（0.32 vs 0.96 TOPS），印证 Thinker 用 W8A8 的选择正确；
   视觉塔保持 FP16 属于精度约束而非性能偏好。

## 附：EdgeIn Thinker 纯文本 prefill 基线（E0 统一口径）

用 `src/prefill_bench.c`（`RKLLM_INPUT_TOKEN` 精确控制 token 数，纯文本无视觉/音频，预热 1 次 + 测 3 次）：

| 输入 tokens | prefill 耗时 | 吞吐 |
|---:|---:|---:|
| 64 | 716.8 ms | 89.3 tok/s |
| 128 | 1436.8 ms | 89.1 tok/s |
| 256 | 2853.6 ms | 89.7 tok/s |
| 512 | 5702.5 ms | 89.8 tok/s |

**稳定 ~89.5 tok/s（11.2 ms/token）**，线性度极好。折算有效算力 \(4\times89.5=0.358\) TOPS ≈ 6% 峰值，
仍只有单 GEMM 峰值 0.964 TOPS 的 **37%**。

日志同时暴露 RKLLM 1.3.1 的线性注意力缓存复用行为：
`W rkllm: KV cache reuse failed: require full prefix match and cache_tokens < input_tokens. got cache=64(matched=64) input=64. Cache cleared.`
每次等长输入都尝试复用后清空缓存——这与 P0-D Deadlock 中「清 KV 后重建」的触发路径高度相关。

## 与 E0 的关系

E1 给出硬件 GEMM 基线（~0.96 TOPS），Thinker 纯文本基线 89.5 tok/s（0.358 TOPS）；
E0 多模型对照（标准 Attention vs 混合线性注意力）将回答：
损失的那 2.7 倍究竟来自 GatedDeltaNet 架构/kernel，还是 RKLLM 运行时整体调度。
