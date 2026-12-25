# P1：LM Head 直接 INT8 打分（省去反量化与 logits 拼装）

日期：2026-12-25
基线：GitHub `4eeca67`（E5.1 集成版）

## 改动

`src/e4b_model.c` 的 `lm_head_run`：
- 删除 `g_logits`（63.6 MB）与 `rk_run` 的 INT8→float32 反量化（每轮 15.9M 元素）；
- 只做 `neon_quant8(h)` + `rknn_run`，直接在 `omem[0]->virt_addr` 的 INT8 字节上按 `(p - zp) * sc` 即时计算 top-1 / cosine；
- verify 模式额外打印 `quant / npu / score` 分解（`score` 为校验专用，不计入真实推理耗时）。

## 实测（M=64，64 token，24 层 + 32 分片 LM Head）

| 配置 | 24 层 | LM Head（P0 → P1） | 端到端（P0 → P1） | 精度 |
|---|---:|---:|---:|---|
| 三核 `CORE_0_1_2` | 496.1 ms | 195.9 → **97.9 ms**（2.0×） | 694.2 → **594.0 ms / 107.7 tok/s**（+16.8%） | — |
| 单核 `E4B_CORE0=1` | 600.3 ms | 208.9 → **112.8 ms**（1.85×） | 818.9 → **713.2 ms / 89.7 tok/s**（+14.7%） | `logits_cos=0.977221`, `top1=41/64` |

P1 估算值为 108.6 tok/s，实测 107.7 tok/s（误差 <1%）。三核 LM Head 97.9 ms 中 `quant=5.6 ms`、`npu=92.3 ms`，已接近独立探针 91.1 ms 的纯推理水平；单核 112.8 ms 对应 `quant=5.2 + npu=107.6`，与独立探针 106.8 ms 一致。

精度与 P0（`logits_cos=0.977581`, `top1=38/64`）持平，差异来自 24 层 W8A8 隐层误差与运行间波动，非 P1 引入。

## 下一步

P2：双流交错 batch=2，验证 CPU/NPU 泳道重叠能否把 24 层吞吐再提 ~1.47×。
