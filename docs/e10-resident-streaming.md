# E10：常驻单进程流式 Runtime 改造

日期：2026-12-30。目标：把 E9.x 的离线串行级联改造成常驻流式，缩小与官方 RK3588 定制 runtime（0.5～0.7 s 平均响应延迟）的差距。

## 已完成：E10.1 常驻单进程 + token 级语音流

`src/e10_resident.c` 将视觉塔、Thinker M=1（96 子进程 + 32 LM Head 分片）、Talker（177 子图）、Codec 全部装进**一个常驻进程**，启动时一次预热全部 RKNN 上下文，通过 TCP 18890 提供流式接口：

- `VISION <nbytes>` + `[256,1536] FP32` → `VTIME <ms>`
- `ASK <ntok> <max_new> <ids...>`（负 id `-1-k` 表示第 k 个 visual token）→ 每生成 1 个 token 立即回 `TOKEN <id> <thinker_ms>` + `AUDIO 7680` + 1920 float32 PCM + `FRAME <ms>`，最后 `DONE <total> <first_audio>`
- `RESET` / `BYE`

库化改造（均保持原 CLI 行为不变）：`src/e5_autoregressive.c` 新增 `e5_init/e5_step/e5_reset/e5_get_embed/e5_load_state`；`src/e84_talker_fused.c` 新增 `e84_init/e84_reset/e84_frame`；`src/e4b_model.c` 新增 `e4b_init/e4b_prefill/e4b_save_state/e4b_release`；客户端 `src/e10_client.py` 按官方 chat template 组 token。

### 板端实测（DAYU210，RKNPU 0.9.8，用户态 2.3.2，DRM 路径）

| 项 | 结果 |
|---|---|
| 启动预热（全部 306 个 RKNN 上下文） | **12.0～13.0 s**，视觉塔预热 574 ms；常驻后每轮不再支付 |
| 视觉塔 `vision_256.rknn` | **621～633 ms**（[256,1536] → 64×2048） |
| Thinker M=1 `CORE_0` 单核 | **370～400 ms/token**（DDR 单核读带宽约 5.2 GB/s） |
| Thinker M=1 `CORE_0_1_2` 三核 | **135 ms/token**（快 2.65×），但第 46 token 触发 `failed to submit!` 并挂起，不可用 |
| Talker + Codec（`CORE_1` + `CORE_2`） | **317～399 ms/帧**（三核并发 DDR 争用下） |
| 端到端（真实 85 s 视觉帧 + 80 token M=1 预填充 + 8 token 生成） | 首声 **32.89 s**，总计 37.91 s；PCM 15360 samples，peak 0.210 |
| 端到端（纯文本 13 token 提示 + 6 token 生成） | 首声 **5.55 s**，总计 9.25 s |

稳定部署配置：`OMP_NUM_THREADS=4 E10_CORE012=0 E810_CORE=1 E810_CODEC_CORE=2`（按上下文独占物理核，避免 `failed to submit`）。

## 两个阻塞性发现

### 1. 板端 NPU 内存池约 4 GB，M=64 预填充与 M=1 解码无法同驻

各模型 RKNN 占用：Thinker M=1 1811 MB + embed mmap 970 MB + Talker 177 子图 1000 MB + 视觉塔 650 MB + Codec 221 MB ≈ 3.68 GB（已接近上限）；M=64 预填充另需 1369 MB。实测 `E10_M64=1` 在 `e84_init` 或 `e5_init` 阶段报 `failed to malloc npu memory`。已实现 `e4b_release()` 在预填充后释放 96 个上下文，但初始化阶段仍超限。

因此 80 token 的 M=1 预填充耗约 27 s，是首声延迟的主要来源（而 M=64 批量预填充 64 token 仅约 0.6 s）。

### 2. LM Head 输出 INT8 饱和：已定位并修复（E10.3）

纯文本 prompt `<|im_start|>user\n你好，请介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n` 原输出 `2,0,0,0,0,`。逐层对照定位结果：

- 板端 final hidden 范数 `146.91` vs PyTorch 参考 `149.21`，用 PyTorch 权重对板端 hidden 打分 top-1 为 `248068 (<think>)`，与参考一致 → **24 层 Thinker 主体正确**；
- `src/e10_lm_probe.c` 单独测 32 分片 LM Head：分片 31 的 `248068` 对应 logit 板端 `10.5767` vs PyTorch `17.4866`，其余 7759 个输出 cos `0.99798`、RMS 误差 `0.278`；
- `10.5767 = (127 - (-9)) × 0.07777`，即**输出 INT8 饱和**（校准集 `e5-lmhead/cal` final hidden 范数仅 124.8，真实 prompt 的长尾 logit 超出量程被截断到 127）。

**免重导修复**：MatMul 线性，输入乘 `E10_LM_ALPHA=0.5`、输出 logits 除以 `0.5`（已在 `src/e5_autoregressive.c` 的 `e5_step` 实现）。实测首个 token `248068 (<think>)` 与 PyTorch 参考完全一致，随后生成 `<think>\n\n</think>\n\n我是一通…` 连贯中文；`alpha=0.6` 时分片 31 该 logit 恢复到 `17.4983`（参考 `17.4866`）。

### INT4 可行性核查（回答「INT4 会不会降性能」）

- 速度上 INT4 是**提升**而非下降：M=1 decode 受 DDR 读带宽限制，权重减半理论接近 2×；精度上分组 INT4 通常损失较小，但需实测。
- **但当前工具链无法把自研 Thinker 的 96 个 RKNN 子图导出为 INT4**：实测 `rknn-toolkit2 2.3.2` 对 `rk3588` 仅允许 `w8a8`（`w4a16/w8a16` 均报 `not support in 'rk3588'`）；官方 release notes 显示 2.3.0 的 `w4a16` 只支持 RK3576、2.5.0 的 `w4a8/w4a16` MatMul 只支持 RK3562。
- `rkllm-toolkit 1.3.1` 的 `w4a16_g32/g64/g128` 支持 RK3588，可用于把 `model.rkllm` 从 2.8 GB 降到约 1.5 GB，但 RKLLM 不暴露隐藏态，不能替代自研 Thinker 的统一前向。

## 与官方定制 runtime 的真实差距

官方 README 明确说明：**开源只含权重与 NVIDIA GPU 参考 runtime**；RK3588 的 0.5～0.7 s 来自未公开的芯片定制推理程序（需联系 EdgeInstant 做芯片适配）。官方声明实时全双工需要 <1 TOPS 与 <20 GB/s 带宽；我们实测 M=1 Thinker 单核有效带宽仅约 5.2 GB/s，三核 13.9 GB/s 已逼近 DDR 上限 15.41 GB/s，但三核受 RKNPU 0.9.8 驱动缺陷限制不可用。

## 下一步（按投入产出排序）

1. **LM Head 抗饱和已修复**，使「Thinker 一次前向同时产出文本 + E6 隐藏态」成为可能；下一步去掉 RKLLM 二次前向，直接由常驻 Thinker 生成回答并驱动 Talker/Codec。
2. **解决 4 GB NPU 内存池约束**：要么自研 RK3588 INT4/INT4-like 反量化 kernel（工具链不支持 RK3588 w4a16），要么将 M=64 预填充改为独立进程并通过状态文件交接（E7.1 格式已验证），使首声从 32.9 s 降到约 3 s。
3. **长运行稳定性**：12 token 连续生成时服务进程在 `E10 CONN` 后静默退出，需加进程级看门狗与重启恢复。
4. E10.4 全双工决策（StateHead/DecisionHead）接入常驻服务，恢复真实语义打断。
