# E4b-M：M=128/256 批量 prefill 探针（2026-12-24）

## 目的

E3b profiling 显示瓶颈已转移到 NPU W8A8 GEMM（linear 层 79%、full 层 89%，实测 ~0.370 TOPS，仅为 E1 单 GEMM M=64 0.673 TOPS 的 55%）。E1 同时显示 M=64→256 单 GEMM 吞吐从 0.673→0.964 TOPS（+43%）。本探针用第 0 层（linear）与第 3 层（full）的 4 个真实 W8A8 子图，直接测量 M=64/128/256 下的吞吐。

## 方法

`src/e4b_mbench_export.py` 用真实激活校准集导出 M=128/256 子图（校准行由已有 M=64 真实激活拼接 2×/4× 得到）；`src/e4b_mbench.c` 在板端加载 4 个子图，2 次 warmup + 6 次计时，包含输入 INT8 量化与输出反量化。

## 结果（三核 NPU，W8A8）

| 层类型 | M | qkv | o | mlp_up | mlp_down | 合计 | 吞吐 |
|---|---:|---:|---:|---:|---:|---:|---:|
| linear | 64 | 3.96 | 1.52 | 4.96 | 5.05 | 15.49 ms | 4131 tok/s |
| linear | 128 | 6.17 | 2.41 | 7.77 | 8.61 | 24.95 ms | 5129 tok/s |
| linear | **256** | 10.60 | 4.44 | 12.83 | 16.02 | **43.88 ms** | **5834 tok/s (+41%)** |
| full | 64 | 2.51 | 1.35 | 5.00 | 5.02 | 13.89 ms | 4606 tok/s |
| full | 128 | 3.99 | 2.58 | 7.87 | 8.61 | 23.04 ms | 5556 tok/s |
| full | **256** | 7.38 | 4.49 | 13.40 | 16.16 | **41.43 ms** | **6180 tok/s (+34%)** |

**M=256 的 NPU GEMM 吞吐较 M=64 提升 41%（linear）/ 34%（full）**，与 E1 单 GEMM +43% 高度一致，说明批量 prefill 的收益确实来自 NPU 利用率提升，而非偶然噪声。

## 24 层外推

- NPU：linear 21.03×1.41 ≈ 29.7 ms，full 18.83×1.34 ≈ 25.2 ms
- CPU：GDN 按 4 个 64-token chunk 线性缩放约 20.7 ms；full SDPA 为 O(M²) 约 16×1.6 ≈ 25.6 ms
- 合计 linear ≈ 52.9 ms、full ≈ 43 ms → 18×52.9 + 6×43 ≈ 1210 ms / 256 token ≈ **212 tok/s**（当前 M=64 为 102.4 tok/s，约 2.1×）

## 代码准备（待 chunge 网络恢复后执行）

- `src/e4b_calib.py`、`src/e4b_export.py` 已参数化支持 `M` / `OUT` / `NS`
- `src/e4b_model.c` 已支持 `-DM=256`：`gdn_kernel` 按 CH=64 分块处理（conv1d 跨块取 3-tap 历史，每块零初始状态；跨块递归状态传递仍属 E4b+），`full_attn_kernel` 动态支持任意 rows 与完整因果 SDPA
- `src/build_e4b.sh` 支持 `bash build_e4b.sh 256 e4b_model_m256`

## 阻塞

chunge（`10.20.72.30:20260`）当前网络不可达（无到 10.20.0.0/16 的路由，公网正常），M=256 全 24 层校准、96 子图导出与板端验证待 VPN/内网恢复后继续。
