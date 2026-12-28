# E8.8：P0～P3 优先级评审逐条核验

日期：2026-12-28
环境：DAYU210 / RK3588S，RKNPU 0.9.8，Runtime 2.3.2，`CORE_0` 单核 + 4 线程 A76

## 结论

> 口径补充（E8.10）：本报告的 1.556 与 453.5 ms 为连续生成**边际**口径；单轮 8 帧含首帧 prefix 时 Talker 约 688 ms，端到端 RTF 约 1.922。

保真前提下，当前端到端稳态 RTF 1.556（995.7 ms / 0.64 s 音频）已接近单核 NPU 上「量化 + 图优化」的硬下界：**P0 的前两条建议无法把 RTF 降到 <1**，第三条（轻量 Vocoder）才是唯一能真正减少计算量的路径。P1 的量化与异步两条均受精度/单核限制；P2 的 256 tok Prefill 与常驻状态链路口径不符；P3 已生效。

## P0：Codec 542 ms → RTF < 1.0

端到端 RTF < 1 要求 8 帧 Codec ≤ `640 − 453.5 = 186.5 ms`（相对当前 542.2 ms 需 2.9× 提速）。

| 建议 | 核验结果 | 判定 |
|---|---|---|
| 1. 降低 auto-hybrid 精度/采样率 | RKNN 2.3.2 在 `rk3588` 实际仅支持 `w8a8`（`w8a16`/`w4a16` 均在 build 阶段报 `not support in rk3588`）。已穷尽 FP16 621.4 ms（cos 0.999945）、auto-hybrid 542.2 ms（cos 0.98685）、全 W8A8 469.6 ms（cos 0.895455）。最好速度 469.6 ms 对应端到端 RTF 1.442，仍 >1 且音质明显受损。采样率 24 kHz 由模型结构决定，改采样率需重训。 | 不可达 |
| 2. 减少单次帧数 8→4 | 计算量与音频时长同比减半：542.2→~271 ms、0.64→0.32 s，**RTF 约 0.847 不变**；仅降低首帧输出延迟，不能提吞吐。 | 方向误解 |
| 3. 更轻量 Vocoder 架构 | 唯一真路径。ONNX 权重分布：MatMul 188.7 MB（62 个）、Conv 126.7 MB（60 个，k=7 大核）、ConvTranspose 106.9 MB（12 个，最大 `m.decoder.1.block.1.conv` 75.5 MB `[1536,768,16]`）、Gather 33.6 MB。裁剪大 kernel（16→8、7→5）、降通道或换轻量上采样可显著减计算量，但需重导/重训并验收 PCM cos。 | 可行，需重构 |

## P1：状态更新 613 ms → 释放 ~200 ms

613 ms = 声学编码 343.5 ms + Thinker 前 8 层 270 ms；1000 ms 周期占 61%。

| 建议 | 核验结果 | 判定 |
|---|---|---|
| 1. 裁剪前 8 层或量化 | 减层会偏离官方 StateHead 输入语义（当前 `feats48` cos 0.974263，已接近量化噪声水平）。声学 W8A8 从 343.5 降到 119.5 ms（2.88×），但常驻服务 `since_bc=0` 工作点概率翻到 `noise_echo 0.98`。本轮复测三种校准算法：normal cos 0.973206、kl_divergence cos 0.90929、mmse 构建需 4+ 小时已中止；无安全量化工作点。 | 风险高 |
| 2. 异步流水线重叠 | 声学编码与前 8 层均抢同一 NPU 单核 `CORE_0`（三核存在静默数值损坏与 `failed to submit`），无法真正并行重叠；仅 CPU/NPU 交替有有限收益。 | 受限 |

## P2：状态 Prefill 256 tok → TTFT 减少 1~2 s

口径需更正：常驻服务的**状态 Prefill 只有 52 token**（4 个 `state_prefix_ids` + 48 audio slots），实测约 270 ms，已计入 P1 的 613 ms。256 token / 2.25 s（113.9 tok/s）是**文本生成 Prefill**，且 `Session` 已维护 18 个 GDN 状态 + 6 个 full 层 KV cache 做增量更新，不会每轮全量重算。只有新会话冷启动才会出现 256 tok 一次性 Prefill；如确有该场景，再评估缩短 M 值。

## P3：回退 PC SAPI TTS

**已生效**：`README.md` 已知限制明确写明「当前交互语音仍由 PC TTS 承担」，原生语音为板端闭环/高质量离线模式。建议保持这一策略，直到轻量 Vocoder 或 RKNPU 多核修复使 RTF < 1。

## 建议的下一步

1. 保持 P3 回退策略，把 Talker 与 Codec 串成**流式逐帧解码**，先把首帧音频延迟从 ~996 ms 降到 ~125 ms（1 帧 Talker 56.7 + 1 帧 Codec ~67.8），改善感知延迟但不改 RTF；
2. 若要硬达 RTF < 1，启动轻量 Vocoder 重构（优先裁最大 ConvTranspose k16 与 k7 卷积），目标是 Codec 8 帧 ≤ 186 ms；
3. 持续跟进 Rockchip Issue（`docs/rockchip-issue-draft.md`），多核恢复后可把 Codec 与前 8 层错核并行。
