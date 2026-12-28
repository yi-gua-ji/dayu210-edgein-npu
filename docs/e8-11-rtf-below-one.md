# E8.11：把端到端 RTF 降到 1 以下的路径

日期：2026-12-28
环境：DAYU210 / RK3588S，RKNPU 0.9.8，用户接受偶发数值错误

## 当前进度与达标缺口

| 阶段 | 8 帧耗时 | 说明 |
|---|---:|---|
| E8.5 基线（单核，含冷启动） | 2576 ms | RTF 4.025 |
| E8.6/8.7（单核，融合 + mix3 + hybrid） | 1230 ms | 单轮含首帧，RTF 1.922 |
| E8.10（双核流水 + 4 帧 hybrid） | 1041 ms | RTF 1.627 |
| **E8.11（+ prefix KV 缓存）** | **858 ms** | **RTF 1.341**（3 次均值） |

RTF < 1 要求 8 帧（0.64 s 音频）总耗时 **< 640 ms**，当前还差 **218 ms**。

## 1. 已落地：Talker prefix KV cache 复用（零精度损失）

Talker 首帧输入 10 token 中前 9 个是固定 `prefix`（`w_prefix` 常量），仅第 10 个是 `codec_bos + text`。因此 9 个 prefix token 的 KV cache 与 text 无关，可在服务启动时预跑一次并缓存 12 层 × 9 token 的 K/V（约 0.44 MB），每次生成直接恢复 `len=9` 并从 `pos=9` 跑 1 个 token。

`src/e84_talker_fused.c` 新增 `E84_PREFIX_CACHE=1`：

| 指标 | 无缓存 | 有缓存 |
|---|---:|---:|
| 首帧 q0 / eos / hidden_norm | 1995 / 10.2812 / 91.1702 | **1995 / 10.2812 / 91.1702**（逐位一致） |
| 首帧 Talker 耗时 | 291.3 ms | **70.7 ms**（省 220 ms） |
| 8 帧双核 hybrid 总耗时 | 1041.3 ms | **858.1 ms**（RTF 1.341） |
| 首帧音频延迟 | 763.6 ms | **562.6 ms** |

## 2. 达标关键：Codec 帧级三核并行（无需重训）

Codec 全因果且**块间无状态依赖**（E8.9 已验证独立解码 N 帧与整段前 N 帧 cos 1.000000、rms_diff 0），因此 8 个 1 帧 Codec 解码任务可以分散到两个物理核心上并行：

- `CORE_0`：Talker（每帧 ~62 ms 产出 codes）
- `CORE_1` + `CORE_2`：各持一个 1 帧 hybrid Codec 上下文，按帧号奇偶轮转解码（每帧 ~80 ms）
- 主循环按帧序收集 PCM，保证输出顺序正确

算术估算：Talker 首帧 70 ms + 后续 7 帧由 `max(62, 80/2=40) = 62 ms/帧` 决定，最后一帧 Codec 收尾 ~80 ms → 总约 `70 + 7×62 + 80 ≈ 584 ms`，**RTF 0.91 < 1**。实现见 `src/e84_talker_fused.c` 的 `E810_FRAME_PAR=1`（待板端实测）。

若两核并发带宽争用导致单帧 Codec 从 80 ms 涨到 100 ms，节拍仍为 62 ms/帧，总约 624 ms，仍 < 640 ms。

## 3. 长期路径：轻量 Vocoder

若帧级并行仍因带宽争用无法稳定 < 640 ms，则需降低 Codec 计算量（当前 4 帧 hybrid 286 ms、8 帧整块 542 ms）：
- `src/e89_codec_prune.py` 已证明直接裁卷积 kernel 不可行（ConvTranspose k16→8 cos 0.0066）；
- 需通道剪枝（`decoder_dim` 1536→768）+ 蒸馏微调，或换轻量 HiFi-GAN 类声码器重训以匹配 16 路 RVQ codes，目标 Codec 8 帧 ≤ 350 ms。

## 4. 结论

最短达标路径是**纯调度优化**：prefix KV 缓存（已落地，省 220 ms）+ 1 帧 Codec 双核帧级并行（预计再省 ~270 ms），不损失音质、无需重训，预计 RTF 0.91～0.98。生产部署仍需进程级看门狗应对 RKNPU 0.9.8 长运行偶发挂起。
