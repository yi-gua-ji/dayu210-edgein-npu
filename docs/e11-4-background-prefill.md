# E11.4：后台预填充 + 增量上下文（文本正确、首声约 5 s）

日期：2026-12-30。目标：在不牺牲文本正确性的前提下，把真实视觉问答首声压到 3~5 s。

## 一、为什么改走后台预填充

E11.2 实验证明，M=16 与 M=1 两套独立校准的 W8A8 子图量化 scale 相差 28～45%，24 层累积后 GDN 状态 cosine 仅 0.38～0.76，即使统一为单一 M=16 引擎（含 RoPE 表越界修复）仍输出 `izar` 重复。RK3588 工具链不支持动态 shape 或共享量化 scale，因此「预填充后交接给 M=1 解码」这条路不可用。

E11.4 换一个思路：**全程使用已验证正确的纯 M=1 Thinker（零状态交接漂移），把重计算移到用户开口之前**：

```text
用户开口前（后台）：VISION 0.90 s → 69 token（4 prefix + 64 visual + 1 vision_end）预填充 25.69 s
用户开口后（增量）：11 个问题 token 预填充 4.22 s → 首 token 0.45 s → Talker/Codec 首帧 0.37 s
```

这正是官方全双工「边看边听、提前算好」的机制，也绕开了 5 s 内必须算完 80 token 的约束。

## 二、板端实测（`src/e114_bg_resident.c` + `src/e114_bg_client.py`）

输入：iPhone Duo 宣传片 85 s 铰链特写帧的真实 `[256,1536]` patch embeddings。

| 阶段 | 实测 |
|---|---:|
| 启动预热（vision + M=1 128 子图 + Talker 177 + Codec） | 6.3～13.1 s（仅一次），RSS 3385 MB |
| VISION `vision_256.rknn` | 902.4 ms |
| 后台 PREFILL 69 token（M=1） | **25,688.7 ms**（372 ms/tok） |
| ASK 问题增量 11 token | **4,217.4 ms** |
| 首 token 生成 | 454.5 ms |
| Talker+Codec 首帧音频 | 370.5 ms |
| **首声（从 ASK 起）** | **5.048 s** |
| 6 token 总生成 / 语音 | 2603.3 ms / 2190.8 ms |

生成文本连贯：`<think>\n\n</think>\n\n从图片…`（PowerShell 控制台 GBK 显示曾把 UTF-8 误解码为 `ä»Žå›¾ç‰`，token 本身正确）；板端原生 PCM 11520 samples（0.48 s），peak 0.5908。

## 三、边界与下一步

- **三核 M=1 加速不可用**：尝试 `E10_CORE012=1` 让 M=1 单流跑三核，触发 RKNPU 0.9.8 驱动挂起、板端 USB 掉线（与 E7.0/E10.3 一致）。稳定配置为 M=1 `CORE_0`、Talker `CORE_1`、Codec `CORE_2`。
- **距 3~5 s 目标差 0.05 s**：主要开销是 11 个问题 token × 383 ms。若需严格 <5 s，有两条路：
  1. E11.3 层内 3 路子图分核并行（qkv / o / mu+md 绑不同物理核），把 M=1 单步从 383 ms 压到 ~200 ms；
  2. 缩短问题模板或按真实语音节奏流式处理问题 token（边听边算）。
- 常驻服务重启后需先执行 `src/e91_fix_rknpu.sh` 确保 `/dev/rknpu` 符号链接不存在（走 DRM 路径）。
