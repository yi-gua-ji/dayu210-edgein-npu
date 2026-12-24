# E4b.1 + E4b.2：计时口径修正、持久化推理会话与公平批量对照（2026-12-24）

基于评审意见，以 `280f012` 为基线，保留精确 GDN 跨 chunk 递推与 NEON INT8 编解码。

## 一、E4b.1 计时与模式修正

`src/e4b_model.c` 拆分为三种模式（`<dir> [verify|bench|profile] [chunk_M] [total_tokens] [lazy]`）：

| 模式 | 行为 |
|---|---|
| `verify` | 逐层 cosine、最终隐藏层 cosine、`out_final.bin` 导出；参考文件读取与 cosine 全部在纯计算计时之外 |
| `bench` | 1 次 warmup + 3 次纯计算重复，报告中位数 / P95 / tok/s（无参考文件 I/O、无 cosine、无 dump） |
| `profile` | 在 bench 基础上额外输出 `quant / NPU / dequant` 与 8 阶段每层次耗时 |

修正的计时污染：
- 原先 `down` 阶段计时终点位于 `load_f32(ref)` + `cosine()` 之后；现改为 `rk_run(&L[i].md, act)` 立即打点。
- `gdn_kernel` 增加 `prev_state` 参数：首 chunk 零状态时跳过 `k_cumdecay @ S`、`attn_inter`、`v_new` 计算，直接 `core = QK @ vt`，同时仍计算 `S_new` 供后续 chunk 使用。M=64 `attn_kernel` 从 28.0 ms/层降回 6.07 ms/层，干净 bench 中位数 509.8 ms / 64 = **125.5 tok/s**（此前含污染口径 104.6 tok/s）。

## 二、E4b.2 持久化推理会话

新增 `Session` 结构，跨调用持久化：
- `gdn_state[24]`：18 个 linear_attention 层的 recurrent state `[H=16][D=128][D=128]`
- `conv_hist[24]`：18 层 Conv1D 的 3-tap 历史 `[3][QKV=6144]`，跨 chunk 连续
- `k_cache[24]` / `v_cache[24]` + `kv_len[24]`：6 个 full_attention 层的 KV Cache `[MAXSEQ=1024][HKV=2][HD=256]`
- RoPE 位置偏移 `off`：`full_attn_kernel` 按全局位置计算 cos/sin，并对 `0..kv_len+rows-1` 全部缓存做因果注意力

## 三、公平对照（同一段 256 token 输入，全状态连续）

使用完全相同的 `in_x.bin`（256 行）与 `Lxx_ref_out.bin` / `ref_final.bin`，导出 M=128 的 96 个子图（校准自 M=256 真实激活），三组仅 RKNN 批量不同：

| 配置 | 执行方式 | `avg_cos` | 纯计算中位数 | 吞吐 |
|---|---|---:|---:|---:|
| `fair64` | 64 × 4 | 0.9487 | 2459.6 ms (P95 2460.7) | 104.1 tok/s |
| `fair128` | 128 × 2 | 0.9241（首块 0.8137） | 2152.1 ms (P95 2160.7) | 119.0 tok/s |
| `fair256` | 256 × 1 | **0.9444** | **1991.5 ms** (P95 2008.5) | **128.5 tok/s** |

**结论修正：M=256 比 64×4 快 23.4%（128.5 vs 104.1 tok/s）**。此前「M=64 最优、M=256 无净收益」的判断来自两处不可比：①M=64 用零状态、M=256 承担完整状态递推；②verify 输出包含参考文件读取与 cosine 开销，且无 warmup。按同一输入、同一状态语义、纯计算口径对比，批量 prefill 的收益是真实存在的。

`fair128` 首块 `cos_final=0.8137` 偏低，疑为 M=128 子图校准数据直接截取 M=256 激活前 128 行导致量化尺度偏移；第二块恢复到 0.9447。M=256 子图使用完整 256 行校准，无此问题。

## 四、M=256 干净 profile 分解（median 1988.8 ms，128.7 tok/s）

| 阶段 | ms/层/run | 占比 |
|---|---:|---:|
| `rmsnorm_in` | 0.323 | 0.4% |
| `qkv_npu` | 10.452 | 12.6% |
| `attn_kernel`（GDN / SDPA） | 37.167 | 45.0% |
| `o_npu` | 3.895 | 4.7% |
| `add+rmsnorm_post` | 0.766 | 0.9% |
| `mlp_up_npu` | 14.577 | 17.6% |
| `silu_mul` | 2.505 | 3.0% |
| `mlp_down_npu` | 12.984 | 15.7% |
| **合计** | **82.667** | ×24 = 1984 ms |

按 `rk_run` 内部细分（每 run）：INT8 量化 93.0 ms + 纯 NPU 785.9 ms + 输出反量化 127.3 ms = 1006.2 ms（50.6%），其余 CPU 算子 ≈978 ms（49.2%）。**CPU 与 NPU 现在基本各占一半**，后续优化重点应是 GDN 状态递推与分块 SDPA（CPU 侧 37.17 ms/层）。

## 五、稳定性与数值回归

- M=256 连续 6 轮压力测试（6×256 = 1536 token）触发 `failed to submit!`（`Conv:Y2#2`、`Reshape:X_rs`），与 P0-D 的 RKNPU 0.9.8 持续负载稳定性问题一致；本轮 `NRUN=3` 内未复现。
- 新增 `E4B_QTEST=1` 数值回归入口（`quant_selftest`）：覆盖正负半整数、INT8 饱和、非零 zero point、5 种 scale、非 8 倍数尾部（79 元素），校验 `neon_quant8` 与标量 `roundf` 逐元素一致（395 个样本）。

## 六、后续

按评审路线：E5.1 LM Head W8A8 → E5.2 M=1 Decode（权重带宽与小矩阵开销是关键）→ E5.3 完整自回归生成 → E5.4 流式服务 → E6 隐藏层特征与全双工。性能优化支线：GDN 状态矩阵 NEON 优化、分块 SDPA、CPU/NPU 流水并行。现阶段暂停扩大到 M=512。
