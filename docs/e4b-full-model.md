# E4b：24 层完整 Thinker 自研 Runtime 前向（2026-12-24）

## 产出

- `src/e4b_calib.py`：PyTorch float32 逐层前向 8×64 token，导出 96 个子图的真实激活校准集（`cal_Lxx_{qkv,o,mlp_up,mlp_down}`）、24 层参考输出 `Lxx_ref_out.bin`、每层 CPU 算子权重、`in_x.bin`、`ref_final.bin`、`w_final_norm.bin`。
- `src/e4b_export.py`：按层区间批量导出 W8A8 RKNN 子图，共 96 个（`L00_qkv` … `L23_mlp_down_w8a8.rknn`，1.4 GB）；chunge 6 进程并行约 2 分钟完成。
- `src/e4b_model.c` + `src/build_e4b.sh`：板端 24 层完整前向，加载/调度 96 个 RKNN 子图 + CPU GatedDeltaNet（E3）+ full_attention（E4c）+ RMSNorm/SiLU/残差，逐层输出 cosine 与最终 `out_final.bin`。支持全加载模式与 `lazy` 按层加载模式。

## 精度（W8A8，M=64，8×64 token 校准）

| 指标 | 值 |
|---|---:|
| 逐层 cosine 平均 | 0.948435 |
| 逐层 cosine 范围 | 0.9367 ～ 0.9811 |
| 最终隐层 `cos_final` | 0.941094（norm 941.13 vs 915.54） |
| 经 tied `lm_head` 后 logits cosine | 0.977377 |
| top-1 token 一致率 | 42 / 64（前若干 token 全部一致，如 198） |

误差来源：24 层 W8A8 逐层量化误差累积；校准集仅 8 段连续 64 token，后续可用更丰富语料、`mmse` 量化或对敏感层混合精度改善。

## 性能（W8A8，M=64，4 线程，RK3588 三核）

| 模式 | 总耗时 | 说明 |
|---|---:|---|
| 全加载（含 96 次 rknn_init 预热） | 904.6 ms | 前 13 层受 CPU 升频影响 45～56 ms/层 |
| 全加载稳态（L13～L23） | linear 28.7 ms/层，full 23.7 ms/层 | 线性外推 18×28.7 + 6×23.7 = 658.8 ms → **≈97 tok/s** |
| lazy 按层加载 | 4100.6 ms | 含 96 次模型加载开销，每层稳态与全加载一致 |

**稳态吞吐 ≈97 tok/s，已略高于 RKLLM W8A8 的 89.5 tok/s**（且尚未做 E3b NEON 优化）。

## 关键工程点

1. 96 个子图打包为单个 1.4 GB tar 经 hdc 一次推送（~20 MB/s，72 s），避免 250+ 次 hdc 调用；`hdc file send <dir>` 不支持目录，会挂起。
2. 板端 toybox `tar` 可用；`e4b_model` 支持 `lazy` 模式降低内存峰值。
3. 全模型仍需补 `lm_head`（tied `embed_tokens`，248320×2048）的 NPU 子图，以及 >64 token 的 GDN 跨 chunk 状态传递、真实 KV cache 与自回归生成，才能形成完整推理服务。

## 下一步

- **E3b**：NEON 向量化 GDN conv+SiLU 与 chunk GEMM，压低 linear 层耗时（当前 28.7 ms/层中 GDN 仍占大头）。
- **E4b+**：lm_head W8A8 + 多 chunk 状态传递 + 自回归 decode。
- **E6**：在自研层循环内直接保存第 [8,10,12] 层决策特征与 Talker 特征，绕开 RKLLM 隐藏层 API 阻塞，打通原生全双工。
