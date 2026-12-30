# DAYU210 端侧多模态 NPU 助手

在 DAYU210（RK3588S）上为 EdgeIn-Omni-2B 实现的自研推理引擎与实时语义决策系统。

官方 RKLLM 能跑通模型，但不开放中间层隐藏态，调度方式也受限。本项目把 24 层 Thinker 的大矩阵投影放到 NPU（W8A8），把有状态与动态形状算子放到 CPU（GDN 状态递推、SDPA、RMSNorm、SiLU、INT8 编解码），从而获得逐层隐藏态访问、持久会话与自定义调度能力，用于实现原生语义全双工。

## 主要能力

- **完整推理闭环**：24 层 W8A8 NPU/CPU 异构前向，持久会话状态，M=256 批量 Prefill 与 M=1 逐 token 自回归生成，32 分片 LM Head。
- **中间层特征访问**：逐 token 导出任意层 2048 维隐藏态，覆盖决策头所需层与 Talker 所需层；已与 PyTorch 24 层参考对齐。
- **低延迟语义决策**：真实声学前端 → StateHead → DecisionHead，在第 12 层即可输出决策，持续监听时跳过 LM Head，并同步补算后续层以保持状态完整。
- **实时双工链路**：PC 麦克风采集与 Whisper 兼容 Mel 提取，经 TCP 送到板端更新声学状态与决策，再驱动 PC 语音朗读与打断。

## 板端实测

测试平台：DAYU210 / RK3588S，RKNPU 0.9.8，Runtime 2.3.2，单核 NPU + 4 线程 CPU（A76 大核）。

| 项目 | 结果 |
|---|---:|
| Prefill（M=256，持久状态） | 113.9 tok/s（RKLLM 基线 89.5 tok/s） |
| 逐 token 生成（M=1，三核） | 约 9 tok/s |
| 第 12 层决策延迟 | 约 100 ms（完整 token 约 228 ms） |
| 跳过 LM Head 节省 | 约 53 ms/步 |
| 六层隐藏态 vs PyTorch | cosine 0.973～0.9978 |
| DecisionHead（C vs PyTorch） | logits 最大误差 4.2e-7 |
| 48-token 声学编码（NPU） | FP16 343 ms；W8A8 119 ms |
| 板端 8 层声学特征 vs 官方 | cosine 0.9348（W8A8 量化） |
| 原生语音 Talker（8 帧后续边际） | FP16 融合 600.6 ms；mix3 混合 W8A8 453.5 ms（单轮含首帧约 688 ms，prefix 缓存后 504 ms） |
| 原生语音端到端（8 帧 / 0.64 s） | 三核分工 601.3 ms，**RTF 0.939**（首帧音频 161 ms） |
| 视觉塔编码（vision_256.rknn，独立 RKNN） | 761.10 ms/帧（64 visual tokens） |

数据口径与对照实验见 `docs/`，交互式讲解见 `docs/optimization-roadmap.html` 和 `docs/npu-utilization-explainer.html`。换电脑后如何继续全部实验与演示，见 [docs/RECOVERY.md](docs/RECOVERY.md)。

## 演示视频

`out/` 下提供四段 36 s / 720p 演示成片（含中文配音与板端实测 PCM 波形）：语音全双工 `edgein_duplex_demo_voiced.mp4`、仿真视觉全双工 `edgein_duplex_vision_demo.mp4`、Apple iPhone Duo 官方宣传片画面版 `edgein_iphone_duo_duplex_demo.mp4`。生成脚本见 `src/e812_*`、`src/e813_*`、`src/e814_*`；配音支持放真人录音覆盖，宣传片素材的重建命令见 `docs/RECOVERY.md`。

## 系统架构

```text
                      PC（麦克风 / 扬声器）
                         │  Mel 帧 / 决策与播放状态
─────────────────────────┼────────────────────────── TCP 9000
                         ▼
             板端常驻服务 e76_duplex_server
              ├─ 声学子图 state_audio.rknn（48×2048）
              ├─ StateHead → 8 维声学概率
              └─ DecisionHead ← Thinker 第 8/10/12 层隐藏态
                         ▲
                         │ 逐 token 隐藏态流
              24 层自研 Thinker Runtime
              ├─ NPU：96 个 W8A8 投影子图
              └─ CPU：GDN 状态递推、SDPA、Norm、SiLU、INT8 编解码
```

## 快速开始

需要 DAYU210 板端已备好模型权重与 RKNN 子图，编译器与运行库见 `deploy/`。

板端运行批量前向基准：

```bash
cd /data/local/tmp/rkllm-npu
./lib/ld-linux-aarch64.so.1 --library-path ./lib \
  ./e4b/e4b_model ./e4b bench 256 256
```

PC 侧实时双工（先用 USB 连接板子并转发端口）：

```bash
hdc -t <DAYU210序列号> fport tcp:9000 tcp:9000
python src/e76_pc_duplex.py --selftest   # 校验 Mel 提取
python src/e76_pc_duplex.py --tts        # 麦克风 → 决策 → 语音朗读
```

板端常驻服务的启动方式与协议见 `docs/e7-6-streaming-decision.md`。

## 文档导航

**入门与可视化**
- `docs/RECOVERY.md` — 换机续做指南（三端环境、模型资产、重建命令、关键坑）
- `docs/optimization-roadmap.html` — 优化路径交互图
- `docs/npu-utilization-explainer.html` — NPU 利用率与提速路径讲解
- `docs/runtime-cost-breakdown.html` — 正常使用各阶段实测开销交互演示

**引擎设计**
- `docs/e4b-full-model.md` — 24 层完整 Runtime
- `docs/e5-autoregressive.md` — 逐 token 自回归闭环
- `docs/e6-hidden-features.md` — 中间层隐藏态接口与数值对齐

**性能优化**
- `docs/e5-lmhead.md`、`docs/e5-p1-lmhead-direct.md` — LM Head 分片与直接打分
- `docs/e7-2-optimization.md` — GDN 微基准与四线程大核策略
- `docs/e7-4-early-exit.md` — 第 12 层提前决策与跳过 LM Head

**声学与语义决策**
- `docs/e7-3-decision-head.md` — DecisionHead 离线实现
- `docs/e7-6-streaming-decision.md` — 实时流式双工与播放状态同步
- `docs/e7-7-official-state-input.md` — StateHead 官方输入链路与板端验证
- `docs/e7-6-official-live.md` — 常驻服务接入官方声学链路
- `docs/e8-0-e8-1-talker-reference.md` — Talker/Codec 权重审计与原生语音参考
- `docs/e8-3-codec-board.md` — RVQ Codec 导出与板端移植
- `docs/e8-4-talker-board.md` — Talker 板端移植与原生语音闭环
- `docs/e8-6-talker-fusion-quant.md` — Talker 耗时剖析、投影融合与混合量化
- `docs/e8-7-codec-hybrid.md` — Codec auto-hybrid 混合量化
- `docs/e8-8-priority-review.md` — P0～P3 优先级核验
- `docs/e8-9-streaming-and-pruning.md` — 流式逐帧解码与轻量 Vocoder 可行性
- `docs/e8-10-multicore-pipeline.md` — NPU 多核分工并行实现与实测
- `docs/e8-11-rtf-below-one.md` — RTF 降到 1 以下：prefix KV 缓存与三核帧级并行
- `docs/e8-12-demo-video.md`、`docs/e8-13-vision-duplex-demo.md`、`docs/e8-14-iphone-duo-demo.md` — 语音/视觉/宣传片版全双工演示视频
- `docs/e8-10-rknpu-freq-and-sw-mitigation.md` — NPU 降频排查与软件纠错可行性
- `docs/e9-1-board-recovery.md` — `/dev/rknpu` DRM 路径修复与借出期间系统取证
- `docs/e9-2-real-vision-loop.md`、`docs/e9-3-real-npu-video.md`、`docs/e9-4-board-native-voice.md` — 真实宣传片视觉问答与板端原生语音闭环
- `docs/e10-resident-streaming.md` — 常驻单进程流式 Runtime 与官方定制 runtime 差距分析
- `docs/e11-0-e11-1-memory-audit.md` — RKNN 内存审计、精确分段计时与分阶段加载实测
- `docs/e11-2-unified-m16.md` — M=16 短批量预填充与统一 M 引擎（校准 scale 漂移定位）
- `docs/e11-4-background-prefill.md` — 后台预填充 + 增量上下文（文本正确、首声 5.05 s）

**正确性与驱动问题**
- `docs/e7-e70-e71-handoff.md` — Prefill/Decode 状态衔接与长序列漂移
- `docs/e7-1-1-rknpu-drift.md` — RKNPU 数值漂移定位
- `docs/rockchip-issue-draft.md` — Rockchip 反馈材料（英文草稿）

## 已知限制

- **RKNPU 0.9.8 多核静默数值错误**：单核 `CORE_0` 仍存在约 0.1% 单字节大误差，多核还可能触发 `failed to submit`；当前默认单核规避。最小复现 `src/rk_repeat.c` 与提交材料已备好，等待 Rockchip 修复用户态 runtime。
- **W8A8 声学模型**：提速 2.88×，但在部分工作点下声学概率会翻转，默认仍使用 FP16。
- **真实打断待验收**：官方声学链路已接入常驻服务，但仍以单帧真实语音 mel 与回放隐藏态验证，需在连续对话中验收语义打断。
- **原生语音输出已达实时（需看门狗）**：Talker prefix KV 缓存（首帧 291→70.7 ms）+ 三核分工（Talker `CORE_0` ∥ 两路 1 帧 Codec `CORE_1/CORE_2`）下，8 帧 601.3 ms、RTF 0.939、首帧音频 161 ms（5 次全达标）；RKNPU 0.9.8 长运行偶发挂起需进程级看门狗，且存在用户可接受的偶发静默数值错误，因此交互默认仍可回退 PC TTS。
- **与官方 0.5～0.7 s 的差距**：官方开源仅含权重与 NVIDIA 参考 runtime，RK3588 芯片定制程序未公开；板端 NPU 内存池约 4 GB，M=64 预填充与 M=1 解码 + Talker 无法同驻，且自研 Thinker LM Head 尚未通过真实文本生成验收，详见 `docs/e10-resident-streaming.md`。

## 目录结构

| 目录 | 内容 |
|---|---|
| `src/` | 导出、校准、编译脚本，C/C++ 推理与服务端，Python 参考与 PC 客户端 |
| `docs/` | 各阶段实验报告、设计说明、可视化页面 |
| `deploy/` | 板端部署与运行所需配置 |
| `gui/` | 辅助界面 |
| `artifacts/` | 最小复现模型等附件 |
