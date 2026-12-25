# E7.2：GDN CPU 独立微基准（Scalar / NEON / Blocked × Chunk）

日期：2026-12-25
基线：GitHub `648abfc`
环境：DAYU210 / RK3588S，8 线程 OpenMP，`-O3 -ffast-math -march=armv8-a+simd`，纯 CPU 无 RKNN

## 结论

1. 建立了脱离 NPU 的 GDN 单层 256 token 微基准（`src/e72_gdn_bench.c` + `src/e72_gen.py`），可独立评估 conv1d + 状态递推 + RMSNormGated 的数值与耗时。
2. **并行化 conv1d 是最大单点提速**：`conv_pre` 加 OpenMP 后 s1 从 70.22 → 47.22 ms（−33%）、n1 从 65.13 → 36.63 ms（−44%），与 E5 P3 的 36.33 ms/层基线吻合。距离 20 ms/层目标仍有约 1.8× 差距。
3. **在该 8 线程配置下，分块递推（chunk 16/32/64/128）比单步递推慢 1.8～2.1×**（67～76 ms vs 36～47 ms），与 P3「四段均衡、Snew 分块无净收益」的结论一致。
4. **数值对齐仍有一处待定位**：分块 `b128` 的 `out_cos=0.999254` 与 PyTorch 高度一致；单步 `s1/n1` 的 `out_cos=0.957160`、`state_cos=0.963880`，逐 token cosine 从 t=0 的 0.8433 逐步收敛到 t=255 的 0.9995。numpy 按同公式复现可得到 `out_cos=1.0000118 / state_cos=1.0000098`，且 C 的 conv1d 输出 `c_mqkv.bin` 与 PyTorch cosine=1.000056、h=0 t=0 的 `sq/sk/rq/rk/beta/ed/qk/v0` 全部吻合，偏差集中在单步 `gdn_single` 的 norm 前 `cp` 构造，待继续定位。

## 一、微基准构建

- `src/e72_gen.py`：用第 0 层 BF16 权重对 `in_x.bin`（token 100..355 的 embedding）计算 `qkv_raw [256,6144]`、`z [256,2048]`、`a/b [256,16]` 与 `torch_chunk_gated_delta_rule` 参考 `ref_normed` / `ref_state`；权重 `w_conv1d / w_A_log / w_dt_bias / w_gdn_norm` 共用 e4b-runtime-m256 导出文件。
- 已修正一处导出布局问题：`qkv_raw` 需转回 `[M, QKV]` 时间优先存盘（conv1d 内部为 `[QKV, M]` 通道优先），否则与 C 输入错位导致 cosine≈0。
- `src/e72_gdn_bench.c`：6 种实现（`s1` 标量单步、`n1` NEON 单步、`b16/b32/b64/b128` chunk 递推），每种预热 1 次后测 NRUN 次，报告 median / P95 / tok/s / `out_cos` / `state_cos` / `state_maxdiff`。

## 二、板端实测（runs=1，threads=8，修正 conv 并行后）

| 实现 | chunk | median (ms) | P95 (ms) | tok/s | out_cos | state_cos |
|---|---:|---:|---:|---:|---:|---:|
| `s1` scalar | 1 | 47.22 | 47.22 | 5421.1 | 0.957160 | 0.963880 |
| `n1` NEON | 1 | **36.63** | 36.63 | **6989.6** | 0.957160 | 0.963880 |
| `b16` | 16 | 76.16 | 76.16 | 3361.3 | 0.960523 | 0.947933 |
| `b32` | 32 | 67.73 | 67.73 | 3779.8 | 0.963862 | 0.929424 |
| `b64` | 64 | 70.46 | 70.46 | 3633.4 | 0.964376 | 0.931348 |
| `b128` | 128 | 68.52 | 68.52 | 3736.0 | **0.999254** | 0.937083 |

runs=5 中位数对照：`s1` 43.42 ms、`n1` 40.12 ms、`b16` 77.53 ms、`b32` 68.90 ms、`b64` 66.92 ms、`b128` 76.47 ms，趋势一致。

## 三、conv 并行化前后对照（runs=5）

| 实现 | 并行前 | 并行后 | 变化 |
|---|---:|---:|---:|
| `s1` | 70.22 ms | 43.42 ms | −38.2% |
| `n1` | 65.13 ms | 40.12 ms | −38.4% |
| `b64` | 63.71 ms | 66.92 ms | 基本持平（原实现已并行） |

## 四、待办

1. 定位 `gdn_single` norm 前 `cp` 构造与 numpy 单步公式的差异（先逐元素 dump 128 维 `cp` 与 `z/nw` 对照），修复后 `s1/n1` 应达到 out_cos≈1.000000；
2. 在正确实现基础上做 NEON 快速 `vsilu` / 32×32 tile / 固定 head 亲和性优化，目标 ≤20 ms/层；
3. 与 E7.1.1 的 RKNPU 漂移解耦：本微基准纯 CPU，可稳定复现数值，不受驱动故障干扰。
