# E3：GatedDeltaNet 单层 CPU/NEON 实现（2026-12-23）

## 实现与精度

`src/e3_gdn.c` 完整复现 transformers 5.12.1 `Qwen3_5GatedDeltaNet` 到 `RMSNormGated` 输出（不含 `out_proj`），M=64、16 heads、k=v=128、chunk_size=64：

1. depthwise causal conv1d（kernel=4）+ SiLU
2. split q/k/v、l2norm(q,k)、`beta=sigmoid(b)`、`g=-exp(A_log)*softplus(a+dt_bias)`、cumsum decay
3. chunk-wise delta rule：严格下三角 `A_raw=-(k_beta@k^T)*decay`、WY 递推 `A[i,j]+=sum_m A[i,m]*A[m,j]`、对角 `+eye`（含 i=0）、`v_tilde=A@v_beta`、`core=(q@k^T*decay)@v_tilde`
4. `RMSNormGated`: `w_norm * RMSNorm(core, eps=1e-6) * silu(z)`

参考由 `src/e3_ref.py` 用 PyTorch 真实 `Qwen3_5GatedDeltaNet` 模块生成（不含 out_proj 的 normed 输出）。

**精度：cosine = 1.000000，norm 0.095388 vs 0.095388（完全一致）**。

### 调试中修正的三个关键 bug

- `A += eye` 必须在 WY 递推**之后**对所有 i（含 i=0）执行；递推期间对角线保持 0。
- `A[64][64]` 栈数组上三角未初始化（显式清零）。
- 最初误把 `out_proj` 之后的 `gdn(xx)` 输出当参考，导致 cosine≈0；实际 C 实现停在 `RMSNormGated` 之后，`out_proj` 属于 E4。

## 性能（M=64，OMP_NUM_THREADS=4，A76×4）

| 阶段 | 耗时 |
|---|---:|
| conv1d + SiLU | 10.162 ms |
| prep（beta/g/decay/l2norm/head-major 重排） | 3.781 ms |
| chunk delta rule | 10.057 ms |
| RMSNormGated | 2.423 ms |
| **E3 合计** | **26.422 ms** |

已做的优化：conv 从 channel-major（15.99 ms）改 token-major 连续访存（9.96 ms）；q/k/v 重排为 head-major `[h][t][d]` 连续布局；`expf`→`exp2f`、`restrict` 指针。这些合计从 32.7 ms 降到 26.4 ms。

## ⚠️ 当前性能预算：尚不能超越 RKLLM

E2b（W8A8 GEMM + SiLU）14.62 ms + E3（GatedDeltaNet）26.42 ms = **41.04 ms/层**。
24 层外推 ≈ 0.985 s / 64 tok ≈ **65 tok/s**，低于 RKLLM 89.5 tok/s。

要超过 RKLLM，E3 需降到 ≤12 ms/层（约 2.2× 优化）：

| 热点 | 现状 | 优化方向 | 预期 |
|---|---:|---|---:|
| conv + SiLU（393K 次标量 exp2f/除法） | 10.16 ms | NEON 向量化 sigmoid（LUT 或多项式 exp，4-wide） | ~1.5 ms |
| chunk delta rule | 10.06 ms | NEON 手写点积 / cblas 风格 GEMM（A_raw、vt、QK 三个矩阵乘） | ~3 ms |
| prep + RMSNormGated | 6.20 ms | 合并 l2norm 与重排、NEON 向量化 RMSNorm | ~2 ms |

达成后 E3 ≈ 6.5 ms/层，E2b+E3 ≈ 21 ms/层 → 24 层外推 ≈ **122 tok/s**，仍显著超过 RKLLM。

## 下一步

- **E3b（可选性能冲刺）**：NEON 向量化 sigmoid 与 chunk GEMM，验证能否把 E3 压到 ≤12 ms。
- **E4（功能闭环优先）**：把 E2b 的 W8A8 子图与 E3 的 CPU 内核串成完整单层 `hidden → attn_in(GEMM) → GatedDeltaNet → out_proj(GEMM) → residual → LayerNorm → MLP(GEMM) → residual`，验证单层输出与 PyTorch 一致，再扩展到 24 层（E5）。

建议先做 E4 打通功能闭环（E6 价值确定，且可先拿到完整单层数值验证），再回做 E3b 性能冲刺。
