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

### 2. 自研 Thinker 的 LM Head 尚未通过真实文本生成验收

纯文本 prompt `<|im_start|>user\n你好，请介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n` 的板端输出为 `2,0,0,0,0,`，与预期中文无关。这说明当前 32 分片 W8A8 LM Head（或上游隐藏态累积误差）尚未能替代 RKLLM 的文本生成；E9.4 用 RKLLM 生成文本、再让 Thinker 提 E6 隐藏态是有必要的，但这是「两次前向」，无法做到官方那种 Thinker 一次前向同时产出文本与 Talker 隐藏态。

## 与官方定制 runtime 的真实差距

官方 README 明确说明：**开源只含权重与 NVIDIA GPU 参考 runtime**；RK3588 的 0.5～0.7 s 来自未公开的芯片定制推理程序（需联系 EdgeInstant 做芯片适配）。官方声明实时全双工需要 <1 TOPS 与 <20 GB/s 带宽；我们实测 M=1 Thinker 单核有效带宽仅约 5.2 GB/s，三核 13.9 GB/s 已逼近 DDR 上限 15.41 GB/s，但三核受 RKNPU 0.9.8 驱动缺陷限制不可用。

## 下一步（按投入产出排序）

1. **修 Thinker 真实文本生成**：用 PyTorch 参考逐项对照 final norm 与 LM Head 32 分片输出，定位 `2,0,0,` 的根因；这是把文本 + E6 合并成一次前向的前提。
2. **Thinker M=1 改 INT4**：权重从 1811 MB 降到约 900 MB，腾出约 900 MB 空间容纳 M=64 预填充，首声可从 32.9 s 压到约 3 s；同时缓解 DDR 带宽墙。
3. **若 INT4 后仍有余量**：把 M=64 预填充与 M=1 解码放进同一进程，去掉状态文件的磁盘往返。
4. E10.4 全双工决策（StateHead/DecisionHead）接入常驻服务，恢复真实语义打断。
