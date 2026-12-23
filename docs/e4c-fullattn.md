# E4c：full_attention 单层（第 3 层）自研 Runtime 闭环（2026-12-23）

## 架构（Qwen3_5Attention，head_dim=256，8 q heads / 2 kv heads）

```
RMSNorm(w_in_ln) -> NPU f3_qkv (q_proj 4096 / k_proj 512 / v_proj 512)
  -> per-head split q_proj[512] = query[256]+gate[256]
  -> q_norm/k_norm (Qwen3_5RMSNorm: norm(x)*(1+w))
  -> RoPE(partial_rotary_factor=0.25, theta=1e7, 前64维旋转)
  -> GQA causal SDPA (8 q heads, 2 kv heads, h//4, scale=1/sqrt(256))
  -> * sigmoid(gate) -> NPU f3_o (o_proj)
  -> residual -> RMSNorm(w_post_ln) -> NPU f3_mlp_up -> CPU SiLU -> NPU f3_mlp_down -> residual
```

代码：`src/e4c_ref.py`（PyTorch 参考 + 真实激活校准 + 4 个 W8A8 子图）、`src/e4c_layer.c`。

## 精度（W8A8 子图）

| 中间量 | cosine |
|---|---:|
| ln1(x) | 1.000000 |
| q / k / v（含 q_norm/k_norm + RoPE） | 0.999128 / 0.999673 / 0.999709 |
| sigmoid(gate) | 0.999921 |
| causal SDPA raw | 0.999272 |
| ao * gate | 0.999189 |
| x1 | 0.994693 |
| **最终 layer_out** | **0.990306** |

out_norm 42.475 vs 参考 42.879（约 0.9% 累积量化误差）。

## 性能（W8A8，M=64，4 线程）

ln1 0.609 + qkv 4.174 + SDPA 7.681 + o 1.989 + ln2 0.277 + mlp_up 7.233 + SiLU 6.884 + mlp_down 5.595 = **41.201 ms/层**（CPU 频率波动下 SDPA 曾低至 2.97 ms、SiLU 1.78 ms，较好情况约 27～31 ms/层）。

## 调试中定位的四个关键问题

1. **`q_proj` 输出是 per-head 交错 `[q(256), gate(256)] × 8`**，不是「前 2048 q + 后 2048 gate」——`view(...,8,512)` 后 `chunk(dim=-1)` 所致；最初 `cos_q=0.152`，修正后 0.999。
2. **`eager_attention_forward` 内部已 `transpose(1,2)`**，参考脚本重复 transpose 导致布局错乱。
3. **causal mask 写法**：`mask.triu(1).zero_()` 把上三角清零（`in-place` 只改 triu 视图，原全零 mask 不变）→ 变成双向注意力；正确写法是布尔索引把严格上三角设为 `finfo.min`。
4. RoPE 细节：`theta=1e7`、`partial_rotary_factor=0.25`（256 维中仅前 64 维旋转）、`mrope_interleaved` 对纯文本等价于标准 RoPE。

## 阶段总结

至此两种层类型全部打通：
- **linear_attention 层（18 层，E4）**：cos_out=0.981，53.7 ms/层
- **full_attention 层（6 层，E4c）**：cos_out=0.990，27～41 ms/层

下一步 **E4b**：为 24 层批量导出 W8A8 子图并串成完整 Thinker 前向（含 lm_head），验证与 PyTorch 全模型输出一致；之后 **E3b** NEON 性能优化、**E6** 隐藏层特征访问。
