# E11.2：M=16 短批量预填充与统一 M 引擎（3~5 s 首声路径）

日期：2026-12-30。目标：把 80 token 真实视觉问答首声从 12.2 s 压到 3~5 s。

## 一、M=16 子图导出与实测速度

`src/e112_export_m16.py`：复用 M=64 真实激活校准集前 16 行，导出 96 个 M=16 W8A8 子图（`e4b-runtime-m16/`，1.4 GB）。

| 路径 | 80 token 预填充 | 加载（热） |
|---|---:|---:|
| 纯 M=1（`e5_step` × 80） | **29,753.6 ms**（372 ms/tok） | 2,074 ms |
| M=16（5×16 chunk，`e4b_prefill`） | **1,953.8 ms** | **1,951.1 ms** |
| A+B 合并进程（vision 0.81+0.77 + M16 1.95+1.95） | **5,548.0 ms** | — |

M=16 把预填充计算压到 2 s 内（相对纯 M=1 加速 15×），80 token 正好 5×16，无补零。

## 二、M16→M1 状态交接漂移（根因）

用 `src/e112_state_probe.c` 生成纯 M=1 80-token 状态，与 `e112_stage_ab` 的 M=16 状态逐层比较（`e7_state_cmp`）：

| 对比项 | 16 token 单 chunk | 80 token（5 chunk） |
|---|---:|---:|
| `conv_hist_L00` | cos **0.9960** | normB=0（全零） |
| `gdn_state_L00` | cos 0.7618（norm 20.18 vs 12.12） | cos 0.7164 |
| `gdn_state_L09` | — | cos 0.3836 |
| `k_cache_L03` | cos 0.8235 | cos 0.7650 |

后果：M16 状态交给 M1 解码后生成乱码（`锛堟敞锛氫互涓?d茅marrage`），不可用。

**根因**：M16 与 M1 的 96 个 W8A8 子图是两套独立校准，输入/输出量化 scale 系统性不同（如 L00_qkv out2：0.172462 / zp=6 vs 0.134051 / zp=16，差 28%；out0：0.068886 vs 0.047475，差 45%）。相同输入经 24 层逐层放大，GDN 状态与 KV cache 的 cosine 只剩 0.38~0.76，无法保持 argmax。RKNN 工具链在 RK3588 上不支持动态 shape，因此无法让同一组权重同时覆盖 M=16 与 M=1。

## 三、统一 M16 引擎（消除交接漂移）

改为**全程只用一套 M=16 子图**：

- `e4b_model.c`：`forward_chunk` 增加 `active` 参数，NPU 仍跑满 16 行，CPU 侧只递推前 `active` 行；
- `e4b_prefill`：按 `m` 传 `active`（尾块不再补零污染状态）；
- `e4b_step_one`：自回归每步 `active=1`，复用同一份 GDN/KV 状态，同时输出 `[L0,L16,L23]` 6144 维 E6 特征；
- `e4b_load_state`：支持从 A+B 阶段恢复状态；
- `e10_resident.c`：重写为统一 M16 常驻服务（M16 `CORE_0` ∥ Talker `CORE_1` ∥ Codec `CORE_2`）。

## 四、A+B 并行调度（进入 3~5 s）

`e112_stage_ab.c` 用 pthread 让 vision 编码（0.81+0.77 s）与 M16 上下文加载（1.95 s）重叠：

```text
max(0.81 + 0.77, 1.95) + 1.95 (预填充) ≈ 3.90 s
+ 0.4 s (首 token + Talker/Codec) ≈ 4.3 s
```

首轮另加常驻服务冷启动（约 15 s，仅一次）。

## 五、状态

代码已落地，待 chunge VPN 恢复后交叉编译并板端验收（文本连贯性、RTF、首声、30 分钟稳定性）。
