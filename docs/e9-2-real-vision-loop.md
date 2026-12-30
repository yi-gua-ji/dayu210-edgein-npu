# E9.1～E9.3：板端真实视觉输入与问答闭环

日期：2026-12-30。目标：把仿真演示变成 DAYU210 上真实运行的视觉问答链路。

## E9.1：NPU 不可用根因与修复（已解决）

归还后所有 RKNN 模型在 `rknn_init` 报 `Meet unsupported target type: 0xffffffff`。`LD_PRELOAD` 追踪（`src/e91_trace.c`）显示 `/dev/rknpu` 打开成功但 ioctl `0xc0087200` 返回 `ENOTTY`。

从 chunge 上内核源码 `OpenHarmony/OpenHarmony-5.1.0-Release/out/kernel/src_tmp/linux-6.6/drivers/rknpu/{Kconfig,rknpu_drv.c,rknpu_ioctl.h}` 查到真正原因：

- `0xc0087200` = `IOCTL_RKNPU_ACTION` = `_IOWR('r', 0x00, struct rknpu_action)`，是 **RKNPU 字符设备（miscdev）** 的 ioctl；
- 字符设备只在 `CONFIG_ROCKCHIP_RKNPU_DMA_HEAP=y` 时注册，而当前内核选的是 `CONFIG_ROCKCHIP_RKNPU_DRM_GEM`（`choice` 二选一），因此 `/proc/devices` 只有 `226 drm`，没有 `/dev/rknpu` 字符设备；
- `/vendor/etc/init.rknpu.sh` 却执行 `ln -sfn /dev/dri/renderD129 /dev/rknpu`，把符号链接建在 `/dev/rknpu` 上。`librknnrt.so` 优先探测 `/dev/rknpu`，看到它存在就走字符设备 ioctl 路径并失败；
- 移除该符号链接后，`librknnrt.so` 自动回退到 DRM 路径（`open /dev/dri/card1` + `DRM_IOCTL_VERSION` + `DRM_IOCTL_RKNPU_ACTION`），一切正常。

**修复**：每次启动后执行 `sh /data/local/tmp/rkllm-npu/e91_fix_rknpu.sh`（源码 `src/e91_fix_rknpu.sh`），仅删除 `/dev/rknpu` 符号链接并 chmod DRM/dma-heap 节点，不改系统分区。

**验证**（2.3.2 运行时 + DRM 路径）：
- `e91_rknn_diag2 mini.rknn`：`rknn_init ret=0`，`api=2.3.2 / drv=0.9.8`；
- `vision_latency_probe vision_256.rknn pixels_red_256.bin 5 0`：`median_ms=761.22`（借出前实测 761.10 ms，一致）；
- `model.rkllm`（2.8 GB，md5 `a73d79200543c10efb9dd3f90eef868f`）与 `vision_llm_server` 已恢复，服务监听 18880。

## E9.2：真实宣传片画面 → 板端视觉塔

`src/e92_promo_embeddings.py` 用 `EdgeInstantProcessor` 从 Apple iPhone Duo 官方宣传片（本地 `assets/iphone_duo_promo.mp4`）抽取 3 / 8 / 14 / 85 / 100 s 的真实帧，生成 `[256,1536]` FP32 patch embeddings（与 `vision_256.rknn` 输入一致），并保存对应 JPEG 帧。

`src/e92_vision_client.py` 通过 `hdc fport tcp:18880 tcp:18880` 与板端 `vision_llm_server` 通信（`LOAD <nbytes>` + `ASK <q>` + `FOLLOW <q>` + `CLEAR`）。

## E9.3：板端真实视觉问答实测

| 输入 | 视觉塔 VTIME | RKLLM | 真实回答（节选） |
|---|---:|---|---|
| 红图基线 `pixels_red_256.bin`，问「图中主要是什么颜色？」 | 709 ms | prefill 1355 ms/83 tok，gen 133 ms | 「红色」 |
| 宣传片 3 s 帧，问「这段视频里展示的是什么手机？」 | 624 ms | prefill 1334 ms/85 tok，gen 16463 ms/127 tok | 「根据图片中的视觉信息，这部手机是**荣耀V50 Pro**……标志性的**折叠屏**设计……部分折叠状态」 |
| 宣传片 85 s 铰链特写，问「画面中手机处于什么状态？重点描述铰链或边框材质。」 | 620 ms | prefill 1386 ms/94 tok，gen 8536 ms/66 tok | 「手机处于**闭合（折叠）状态**。铰链和连接处采用深色、带有纹理的材质（可能是碳纤维或金属），与浅色屏幕区域形成强烈对比……可折叠特性，展开后可能呈现轻薄形态」 |

**结论**：视觉输入、视觉塔编码、RKLLM 生成全部是板端真实运行，回答确实随画面内容变化（3 s 展开帧 vs 85 s 铰链帧给出不同描述）。模型能准确识别「折叠屏」和铰链材质，但具体型号受 RKLLM 知识截止限制误认成旧机型——这是真实的模型知识局限，不像仿真视频那样预设「iPhone Duo」台词。

**稳定性**：第二次 `ASK` 后发起 `FOLLOW` 追问时板端 USB 掉线（RKNPU 长运行偶发挂起，与 E8.10 记录一致），需物理重连/重启板子；生产部署需进程级看门狗。

## 与仿真演示的区别

`out/edgein_iphone_duo_duplex_demo.mp4` 是画面/台词/配音编排的仿真演示；本链路才是真实板端「画面 → 视觉塔 → 语言回答」。下一步 E9.4 把回答接入板端 Talker → Codec → PCM 原生语音输出（RTF 0.939），形成完整板端实时演示。
