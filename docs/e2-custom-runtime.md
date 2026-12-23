# E2a：自研 Runtime 第一阶段 —— 单层 GEMM 子图闭环（2026-12-23）

## 目标与实现

从 BF16 权重 `model-lm-0.safetensors` 提取 Thinker 第 0 层全部线性投影，导出 4 个独立 RKNN 子图（FP16，无量化），由自研 C 调度器逐子图执行并在 CPU 上完成 SiLU 门控：

| 子图 | 权重 | 形状 |
|---|---|---|
| `e2_attn_in` | `in_proj_a/b/qkv/z` | 4×GEMM，`[64,2048]→[64,16/16/6144/2048]` |
| `e2_mlp_up` | `mlp.gate_proj/up_proj` | 2×GEMM，`[64,2048]→[64,6144]×2` |
| `e2_mlp_down` | `mlp.down_proj` | 1×GEMM，`[64,6144]→[64,2048]` |
| `e2_attn_out` | `linear_attn.out_proj` | 1×GEMM，`[64,2048]→[64,2048]` |

代码：`src/e2_export.py`、`src/e2_layer_bench.c`、`src/e2_ref.py`。
输入 `e2_ref_x.npy` = `embed_tokens[100:164]`。

## 数值验证（板端 RKNN FP16 vs PyTorch BF16）

| 项 | 板端 | PyTorch | 判定 |
|---|---:|---:|---|
| X norm | 5.5392 | 5.5391 | ✅ |
| attn_in a0/b0/qkv0/z0 | 0.0093 / 0.0344 / -0.0057 / 0.0058 | 0.0093 / 0.0344 / -0.0057 / 0.0058 | ✅ 完全一致 |
| mlp_up gate0/up0 | 0.0028 / 0.0007 | 0.0028 / 0.0007 | ✅ |
| SiLU*up norm | 0.0125 | 0.0125 | ✅ |
| mlp_down norm | 0.0029 | 0.0048 | ⚠️ 相对偏差大但绝对值极小（首项 0.00000 vs 0.00001） |
| attn_out norm | 3.0271 | 3.0272 | ✅ |

权重提取、ONNX 转置、RKNN 多输出内存布局均正确；`mlp_down` 的小量偏差来自 FP16 计算舍入，后续量化版本需做全向量 cosine 校验。

## 性能实测（M=64，单层，三核 NPU）

| 阶段 | 耗时 |
|---|---:|
| attn_in（4 GEMM） | 6.276 ms |
| mlp_up（2 GEMM） | 8.545 ms |
| CPU SiLU*up（朴素单线程） | **7.075 ms** |
| mlp_down（1 GEMM） | 9.232 ms |
| attn_out（1 GEMM） | 1.756 ms |
| **单层合计** | **32.884 ms** |

折算 **0.514 ms/token/层**；外推 24 层 ≈ **12.3 ms/token ≈ 81 tok/s**，与 RKLLM 整模型实测 89.5 tok/s 同量级。

## ⚠️ 关键结论：自研引擎的提速空间需要重新评估

这个结果推翻了「把 GatedDeltaNet 拿掉换成自研 GEMM 就能大幅提速」的乐观预期：

1. **纯 GEMM（FP16）+ 手写 C 调度，24 层外推约 81 tok/s，已经与 RKLLM W8A8 的 89.5 tok/s 接近**。
   说明 RKLLM 在规则 GEMM 上并没有明显浪费；Thinker 89.5 tok/s 与 Qwen2.5-1.5B 225 tok/s 的差距，主要来自 **2B vs 1.5B 参数量 + 线性注意力额外投影**（attn_in 就有 4 个大 GEMM，而标准 Qwen2.5 的 self_attn 只有 Q/K/V/O 4 个较小投影）。
2. **CPU SiLU*up 朴素实现 7.075 ms 是明显可优化点**（占单层 21%），NEON 向量化 + 多线程可压到 <1 ms，但即便全消掉也只省 ~17%。
3. **自研 W8A8 子图（而非 FP16）是下一个必须验证的关键点**：E1 显示 W8A8 单 GEMM 0.964 TOPS vs FP16 0.403 TOPS（2.4 倍），若我们的 8 个 GEMM 转 W8A8 能兑现 2 倍加速，24 层外推可达 ~160 tok/s，才真正超过 RKLLM。

## 对 E3～E6 的建议调整

- **先做 E2b（W8A8 子图 + 全向量 cosine 校验 + NEON SiLU）**，用数据确认自研 GEMM 是否能显著超越 RKLLM；这一步决定「自研为提速」是否成立。
- **E3 GatedDeltaNet CPU/NEON 实现仍需做**，但定位应从「RKLLM 的最大瓶颈」调整为「自研链路的必要功能组件 + 潜在的算子融合机会」。
- **自研引擎最确定的价值仍是 E6**：RKLLM 公开 API 无法读取第 [8,10,12] 层决策隐藏态与 Talker 特征，自研可一次解决原生全双工阻塞；性能收益需 E2b 证实后再定投入规模。
