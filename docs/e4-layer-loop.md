# E4：完整单层（linear_attention）自研 Runtime 闭环（2026-12-23）

## 流程与实现

`src/e4_layer.c` 把 E2b 的 W8A8/FP16 GEMM 子图与 E3 的 CPU GatedDeltaNet 内核串成完整一层（第 0 层，linear_attention）：

```
x -> RMSNorm(w_in_ln) -> NPU e2_attn_in(W8A8) -> a,b,qkv,z
   -> CPU GatedDeltaNet(conv1d+SiLU+chunk delta rule+RMSNormGated)
   -> NPU e2_attn_out(W8A8) -> attn_proj
   -> x1 = x + attn_proj
   -> RMSNorm(w_post_ln) -> NPU e2_mlp_up(W8A8) -> gate,up
   -> CPU SiLU*up -> NPU e2_mlp_down(W8A8) -> x1 + mlp
```

参考由 `src/e4_ref.py` 用 PyTorch 真实 `Qwen3_5RMSNorm` + `Qwen3_5GatedDeltaNet` + MLP 生成，逐段 dump 中间量。

## 精度验证（逐段 cosine）

| 中间量 | FP16 子图 | W8A8 子图（真实激活校准） |
|---|---:|---:|
| `ln1(x)` | 1.000000 | 1.000000 |
| `attn_in` a/b/qkv/z | 1.000000 / 1.000000 / 1.000000 / 1.000000 | 0.999771 / 0.999943 / 0.998450 / 0.999646 |
| GDN normed | 1.000000 | 0.998354 |
| `x1 = x + attn` | 1.000000 | 0.992135 |
| `ln2(x1)` | 1.000000 | 0.986416 |
| **最终 layer_out** | **1.000000** | **0.981074** |

FP16 输出 norm 22.4665 vs 参考 22.4864（0.09% 差异，仅 FP16 舍入）；W8A8 累积量化误差后 cos=0.981 仍可接受。

## 性能（W8A8，M=64，4 线程，三核 NPU）

| 阶段 | 耗时 |
|---|---:|
| ln1 | 0.621 ms |
| attn_in（4 GEMM） | 6.069 ms |
| GatedDeltaNet（CPU） | 21.783 ms（波动范围 8.7～21.9 ms） |
| attn_out（1 GEMM） | 2.225 ms |
| ln2 | 0.144 ms |
| mlp_up（2 GEMM） | 7.557 ms |
| SiLU*up（CPU OpenMP/NEON） | 1.776 ms |
| mlp_down（1 GEMM） | 5.304 ms |
| **单层合计** | **53.687 ms** |

按 53.69 ms/层外推 24 层 ≈ 1.29 s/64 tok ≈ **50 tok/s**；按 GDN 较好情况 8.7 ms 外推 ≈ **66 tok/s**。均低于 RKLLM 89.5 tok/s，需 E3b 性能冲刺，但 E4 已证明**功能完整闭环可行**，E6（隐藏层特征访问，打通 Talker/全双工）价值确定。

## 调试中定位的三个关键问题

1. **`Qwen3_5RMSNorm` 是 `norm(x) * (1.0 + weight)`，不是 `* weight`**（与 `Qwen3_5RMSNormGated` 不同）。最初误用 `* weight` 导致 `cos_h=0.70`，修正后 1.000000。
2. **RKNN FP16 模型输出可能是 `RKNN_TENSOR_FLOAT16`**，必须做 half→float 解码；漏掉该分支会把 FP16 位模式按 float32 读成 1e36 垃圾（`cos_ai≈0`）。
3. **W8A8 必须用真实中间激活校准**：最初用原始 embedding 校准，而实际输入是 RMSNorm 后的 `h` 与 GDN normed 输出（尺度差 10～80 倍），导致 `cos_x1=0.26`；用 `src/e4_calib.py` 重校准后 `cos_x1=0.992`、最终 `cos_out=0.981`。

## 下一步

- **E4b**：扩展到 24 层（需增加 6 层 full_attention 的 QKV/O 投影 + RoPE + SDPA，以及 lm_head），验证完整 Thinker 输出与 PyTorch 一致。
- **E3b**：NEON 向量化 conv+SiLU 与 chunk GEMM，把 GDN 从 8.7～21.9 ms 压到 ≤6 ms，使全模型吞吐超过 RKLLM。
- **E6**：在自研层循环中直接保存第 [8,10,12] 层决策隐藏态与 Talker 特征，解决 RKLLM 公开 API 阻塞。
