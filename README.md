# DAYU210 端侧多模态 NPU 助手（自研 W8A8 异构 Runtime + 原生语义全双工决策）

在 **DAYU210（RK3588S，OpenHarmony HiHopeOS，RKNPU 0.9.8）** 上，以 **RKLLM 路线为历史基线（Phase A）**，
自研 **24 层 W8A8 NPU/CPU 异构 Runtime** 运行 EdgeIn-Omni-2B Thinker，并获得 RKLLM 公开 API 不具备的
**逐 token 任意中间层隐藏态访问能力**，在此基础上打通真实声学前端 → StateHead → DecisionHead 的语义决策闭环。

> 模型：[EdgeInstant/EdgeIn-Omni-2B](https://github.com/EdgeInstant/EdgeIn-Omni-2B)
> 官方 RK3588 定制运行时不开源；本仓库全部基于公开工具链与自研执行层实现。

---

## 一、当前状态

### ✅ 自研 Runtime 与语义决策（E0 → E7.7，板上实测）

| 能力 | 实测数据 | 报告 |
|---|---|---|
| 单 GEMM W8A8 硬件上限（M=256） | 0.964 TOPS（FP16 0.403） | `docs/e1-matmul-benchmark.md` |
| 24 层 W8A8 自研 Runtime（96 子图 NPU + CPU GDN/SDPA/Norm） | 首次超过 RKLLM 89.5 tok/s；M=256 公平批量 **128.5 tok/s** > 64×4 104.1；CPU 优化后 **132.7 tok/s** | `docs/e4b-full-model.md`, `docs/e4b2-session-benchmark.md`, `docs/e5-cpu-opt-and-instability.md` |
| 默认 4 线程大核（RK3588 4×A76+4×A55）+ 状态递推两遍融合 | 单层 GDN **46.85→30.02 ms**；24 层 Prefill **75.6→113.9 tok/s（+50.6%）** | `docs/e7-2-optimization.md` |
| M=1 完整自回归（token 查表 → 24 层 → LM Head 32 分片 argmax） | 三核 ~9.2 tok/s（109 ms/token），单核 ~4.4 tok/s；DDR 权重 1.88 GB/token，带宽上限 | `docs/e5-decode-m1-probe.md`, `docs/e5-autoregressive.md` |
| E6 任意中间层隐藏态导出（`E6_DUMP`） | 决策层 `[8,10,12]` + Talker 层 `[0,16,23]`，6 层 cos **0.9730～0.9978**；M=1 GDN 递推修复后 `ao` cos 0.999587 | `docs/e6-hidden-features.md` |
| M=256 → M=1 状态无缝衔接（`E4B_STATE_SAVE` / `E7_STATE_LOAD`） | 序列化往返 `maxdiff=0`；逐层状态 cos 0.879～0.998；交接后稳定生成 | `docs/e7-e70-e71-handoff.md` |
| Decision Head 离线与 C 实现（`e73_decision.h`） | 与 PyTorch logits **maxdiff 4.2e-7**、probs 9e-8 | `docs/e7-3-decision-head.md` |
| E7.4 第 12 层提前决策 + "继续听"跳过 LM Head | 决策延迟 **93～104 ms**（比完整 228 ms 早 134 ms）；跳过 LM Head 降至 **174 ms**（省 53 ms） | `docs/e7-4-early-exit.md` |
| 真实声学前端 + StateHead + DecisionHead（E7.5） | `model-duplex.safetensors` 含 `state_head.*`(37) 与 `talker.*`(359)；端到端闭环 | `docs/e7-5-acoustic-decision-loop.md` |
| E7.6 实时流式双工（PC 麦克风 + 板端常驻服务） | 48-token `state_audio.rknn` cos 0.999830/343 ms；PC Mel cos 0.9999707；`HIDDEN` 隐藏态实时流、三时间点声学驱动、SAPI TTS 联动；W8A8 声学 119.47 ms（精度风险，默认 FP16） | `docs/e7-6-streaming-decision.md` |
| E7.7 官方 StateHead 输入语义修正 | 补上 Thinker 前 8 层 + final norm；板端 feats cos 0.9348、下游概率与官方差 <0.03 | `docs/e7-7-official-state-input.md` |

### ✅ RKLLM 路线历史基线（Phase A，已归档）

RKLLM 1.3.1 W8A8：Thinker 纯文本 Prefill 89.5 tok/s / Generate ~9.4 tok/s；
视觉 256/384/512 三档（512 档 3.05s）、音频 10s/4s、图音联合 JOINT、视觉 KV 复用、
PC 流式分句 TTS、实时屏幕流预热、免按键 VAD。详见 `docs/performance-analysis.md` 等历史报告。

### 🚧 未完成 / 已知边界

| 优先级 | 任务 | 说明 |
|---|---|---|
| P0 | 常驻服务切换至 E7.7 官方声学链路 | `e76_duplex_server.c` 仍直接喂 `align(vectors)`，需内联 8 层 W8A8 前向或共享内存协作 |
| P0 | RKNPU 0.9.8 静默数值损坏 | 见 `docs/e7-1-1-rknpu-drift.md` 与 `docs/rockchip-issue-draft.md`；signed INT8 误差 119/180、多核 `failed to submit`，仅能用 `E4B_CORE0=1` 规避，待 Rockchip 用户态库 |
| P1 | E8 原生 Talker + Codec | `talker.*`(359) 与 `codec.*` 权重已齐备，待基准与板端生成（RTF<1） |
| P1 | 声学前端加速与精度兼得 | FP16 343 ms + 8 层 270 ms ≈ 613 ms（1000 ms 周期可持续）；W8A8 119 ms 需改进校准/保留 FP16 IO |
| P2 | GDN 单层 30.02 → 20 ms | 剩余热点 `state_recur=21.95 ms`，需 tile/缓存局部性重构 |
| P2 | 真实麦克风回声抑制 + TTS 打断闭环 | 播放期间麦克风会采到扬声器回声；需 playback-aware 阈值 |

---

## 二、架构（自研 Runtime 路线）

```text
                  Windows PC (sounddevice 16k / SAPI TTS)
                    │  AUDIO / PLAYBACK_START|STOP / DECIDE
────────────────────┼────────────── USB hdc fport tcp:9000 ────────────────────
                    ▼
┌─────────────────── DAYU210 ──────────────────────────────────────┐
│  state_audio.rknn (48×2048) + 4 prefix emb                      │
│        └→ Thinker 前 8 层 W8A8 (e4b_model E4B_DEPTH=8)           │
│              └→ C StateHead (37 tensors) → 8 维声学读数          │
│  24 层自研 W8A8 Runtime  ── E6 隐藏态 [8,10,12] ──┐              │
│  (96 RKNN 子图 / CPU GDN+SDPA / 4×A76 OpenMP)     │              │
│        └→ C DecisionHead (第 12 层提前输出, 93ms) ┴→ action      │
│        └→ HIDDEN 实时流 → e76_duplex_server 三时间点缓存          │
└──────────────────────────────────────────────────────────────────┘
```

历史 RKLLM 服务架构见 `src/vision_llm_server.cpp` 与下文复现步骤。

---

## 三、仓库结构

```text
gui/     PC 控制台（RKLLM 历史路线）
src/     转换与板端程序
  e2_export_w8a8.py / e2_layer_bench.c       E2 单层 W8A8 探针
  e3_gdn.c / e4b_state_ref.py / e5_step_ref.py  GDN 精确状态递推与参考
  e4b_export.py / e4b_model.c / build_e4b.sh    24 层自研 Runtime（verify/bench/profile/dual，E4B_DEPTH）
  e5_lmhead*.py|c / e5_decode_export.py / e5_autoregressive.c   LM Head 分片、M=1 自回归与 E6/E7 接口
  e73_decision.h|c / e73_decision_ref.py         Decision Head C/PyTorch
  e75_acoustic_decision.py / e76_state_audio_export.py|quant.py / e76_state_head.c   声学与 StateHead
  e76_duplex_server.c / e76_pc_duplex.py         常驻双工服务与 PC 实时流/TTS
  e77_official_state_ref.py / e77_rknn_generic.c 官方 StateHead 参考与通用 RKNN 工具
  rk_repeat.c / e72_gdn_bench.c / e7_state_cmp.c 稳定性与性能微基准
docs/    每阶段正式实验报告（e0~e7-7、optimization-roadmap.html、npu-utilization-explainer.html、rockchip-issue-draft.md）
artifacts/rk_repeat_L00_mlp_up_w8a8.rknn        Rockchip Issue 最小复现模型
```

---

## 四、复现要点

- 交叉编译环境：chunge（x86_64）上 `~/edgein/xtool` 的 `aarch64-linux-gnu-g++-11` + `~/edgein/inc|lib`（`GCC_EXEC_PREFIX` 重定位），见 `src/build_*.sh`。
- 板端运行库位于 `/data/local/tmp/rkllm-npu/lib`，用显式 loader：
  `./lib/ld-linux-aarch64.so.1 --library-path ./lib ./e4b/e4b_model ...`
- 默认线程：`e4b_model.c` 自动设 4 线程（A76 大核），`OMP_NUM_THREADS` 可覆盖。
- 规避 RKNPU 漂移：`E4B_CORE0=1`（单核）；历史 RKLLM 模型转换见 `docs/performance-analysis.md`。
- 实时双工：`hdc fport tcp:9000 tcp:9000` 后 `python src/e76_pc_duplex.py --selftest|--simulate|--tts|--live`。

---

## 五、关键结论 / 踩坑记录

- **NEON 舍入**：`vrndq_f32` 向零截断造成 24 层累积偏置（cos 0.94→0.55），必须用 `vrndaq_f32`。
- **RMSNorm 差异**：`Qwen3_5RMSNorm` 是 `norm(x)*(1+w)`；`RMSNormGated` 是 `w*RMSNorm(x)*silu(z)`。
- **RKNPU 0.9.8 静默损坏**：`rk_repeat.c` 最小复现，signed INT8 误差达 119/180，多核触发 `failed to submit`；误差统计须区分 signed 与无符号字节差；Issue 草稿见 `docs/rockchip-issue-draft.md`。
- **4 线程大核最优**：8 线程会把任务分到 A55 小核，导致 Prefill 从 113.9 降到 75.6 tok/s。
- **RKNN 校准数据格式**：RKNN Toolkit 2.3.2 的 dataset 需 `.npy`（不支持 `.bin`）；W8A8 量化默认将输入输出也改为 INT8，需校验下游任务精度。
- **StateHead 输入语义**：官方需 Thinker 前 8 层 + final norm；`audio4.rknn` 的 52 向量不含 4 个 prefix embeddings 且分块不同，不能复用。
- **hdc 坑**：多设备必须 `-t <序列号>`；板端后台进程重定向 `</dev/null >log 2>&1 &`；hdc shell 避免复杂引号与正则。
