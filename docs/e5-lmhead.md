# E5.1：接入 LM Head，打通 24 层 → logits 端到端前向

日期：2026-12-24
基线：GitHub `d93216b`，本阶段产出见 `src/e5_lmhead.py`、`src/e5_lmhead_split.py`、`src/e5_lmhead_split_bench.c`、`src/e5_lmhead_bench.c`、`src/e4b_model.c`

## 结论

**首次在自研 runtime 上从第 64 个 token 的 embedding 一路算到真实 logits 与 top-1 token。** 关键优化是把 248320 维 tied LM Head 按 vocab 切成 32 个 W8A8 RKNN 分片（每片 N=7760），耗时从整块 **503 ms 降到 196 ms（2.6×）**，精度几乎不变（独立探针 `logits_cos=0.99946`、`top1=60/64`）。

## 一、权重与导出

- `thinker.model.language_model.embed_tokens.weight` [248320, 2048]，BF16，tied lm_head（无独立 `lm_head.weight`）。
- ONNX 权重需转 FP16 存储：float32 初始化会让 ONNX 超过 2 GB protobuf 上限（`onnx.checker.check_model` 报错）；BF16→FP16 对常规 embedding 幅度无损，ONNX 降至 971 MB。
- 校准集用真实 final_norm 激活：`e4b-runtime/ref_final.bin` + `e4b-runtime-m256/ref_final.bin` 切成 5 份 64×2048 `.npy`（校准样本形状必须与 ONNX 输入 `[64,2048]` 完全一致，否则 RKNN 报 `input shape (256,2048) is wrong`）。

## 二、分片数与 NPU 效率（M=64，W8A8，3 核）

| LM Head 形态 | 单片 N | 耗时 | 有效算力 | `logits_cos` | top1 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| 整块 1 片 | 248320 | 503.1 ms | 0.130 TOPS | 0.999526 | 60/64 | RKNN 报 `channel is too large, fallback to cpu` |
| 8 分片 | 31040 | 500.3 ms | 0.130 TOPS | 0.999560 | 60/64 | 无明显改善 |
| **32 分片** | **7760** | **91.1 ms**（单核 106.8 ms） | **0.715 TOPS** | **0.999460** | **60/64** | 接近 E1 单 GEMM M=64 的 0.673 TOPS |

精度列为独立探针 `src/e5_lmhead_split_bench.c` 使用 PyTorch `ref_final.bin` 的结果。整块/8 分片/32 分片总权重均约 510 MB（分片只改 N 切分，不增量化）。

**结论**：RKNN 对超大 N 的权重切分效率骤降，N=7760（接近 E1 微基准的 6144）时恢复硬件效率；`channel is too large` 警告是伴随现象而非唯一原因，因为 8 分片仍有该警告且耗时不变。

## 三、端到端集成（`src/e4b_model.c`）

`lm_head_load` 加载 32 个 `lm_head_n32_s{k}_w8a8.rknn`，`lm_head_run` 对 `forward_chunk` 输出的 final_norm 隐层 `h` 逐片执行 `rk_run` 并按行拼装 `[64, 248320]` logits。需按行拷贝：分片输出是 `[M][VCHUNK]` 行主序，直接连续拷贝到 `g_logits + k*VCHUNK` 会打乱 token 行（曾导致 `logits_cos=0.0487`）。

| 指标 | 单核 `E4B_CORE0=1` | 三核 `CORE_0_1_2` |
|---|---:|---:|
| 24 层 median（bench） | 610.0 ms（104.9 tok/s） | 498.3 ms（128.4 tok/s） |
| LM Head（32 分片） | 208.9 ms | 195.9 ms |
| **端到端 24L + LM Head** | **818.9 ms（78.2 tok/s）** | **694.2 ms（92.2 tok/s）** |
| verify `cos_final` / `logits_cos` / top1 | 0.943350 / **0.977581** / **38/64** | — |

`logits_cos=0.977581` 与 E4b 阶段在 PyTorch 中经 tied lm_head 得到的 `0.977377` 高度一致，说明端到端数值链路正确；top1 38/64 相对独立探针 60/64 的差距来自 24 层 W8A8 隐层误差累积（`cos_final≈0.943`）。

集成版 LM Head 195.9 ms 比独立探针 91.1 ms 慢约 2×，多出的开销来自 `rk_run` 的 INT8→float32 反量化（15.9M 元素）与 63.6 MB logits 拼装；对 M=1 decode 可忽略，prefill 可改为直接用 INT8 输出算 top1 省去全量反量化。

## 四、下一步

E5.2：M=1 Decode 路径（权重带宽 / 小矩阵调用开销 / 单 token GDN 递推 / KV Cache 增量更新 / lm_head 位置选择），随后 E5.3 完整自回归生成。
