# 换机续做指南（Continuity / Recovery）

更新日期：2026-12-28。目标：换一台 Windows 电脑后，仅凭本仓库 + 备份的 SSH 密钥即可继续全部实验与演示，无需翻聊天记录。

## 1. 三端分工与连接信息

| 端 | 系统与路径 | 用途 |
|---|---|---|
| 本地 Windows | 本仓库 `D:\BME\EdgeIN\PC\dayu210-edgein-npu`；hdc `D:\tools\hdc\toolchains\hdc.exe` | 文件编辑、git 提交、USB 直连板子的 hdc/烧录/串口 |
| chunge 服务器 | `ssh chunge` → `ycg@10.20.72.30:20260`，密钥 `~/.ssh/id_ed25519_chunge`；Ubuntu 22.04，32 核 / 125 GB / 3.6 TB；工作根 `/home/ycg/edgein` | 全部模型下载、转换、量化、交叉编译、视频渲染、脚本执行 |
| DAYU210 板 | RK3588S，序列号 `c4010b545753432020f0e439a0bf6c00`，HiHopeOS 6.1.0.35，8 GB，RKNPU 0.9.8；板端目录 `/data/local/tmp/rkllm-npu` | 实测运行、fw/lib 与 rknn 子图 |

**用户约定**：所有实验、测试、脚本执行走 `ssh chunge`；本机只做编辑、git 与 USB 直连板子的 hdc 调试。chunge 的 `/home/ycg` 顶层已整理，脚本在 `~/edgein/scripts/`、日志在 `~/edgein/logs/`、模型 tar 在 `~/edgein/archives/`、wheel 在 `~/edgein/packages/`、辅助工具在 `~/edgein/tools/`、演示素材在 `~/edgein/assets/`、配音在 `~/edgein/audio/`、成片在 `~/edgein/out/`。

## 2. 仓库中有什么、没有什么

- 入库：`src/`（106 个导出/校准/编译脚本、C/C++ 推理与服务端、Python 参考与 PC 客户端）、`docs/`（各阶段报告与交互 HTML）、`deploy/`、`gui/`、`artifacts/`（Rockchip Issue 最小复现模型）、`out/`（演示视频 mp4）。
- 不入库（`.gitignore`）：`*.rknn`、`*.onnx`、`*.safetensors`、`*.bin`、`*.npy`、`*.rkllm`、`*.gguf`、`lib/`。这些需按第 4 步从 ModelScope/release 获取或在 chunge 上重新导出。

## 3. 换机恢复步骤

### 3.1 本地 Windows

1. 安装 Git + Git Credential Manager，clone `https://github.com/yi-gua-ji/dayu210-edgein-npu.git`。
2. 备份并恢复 `~/.ssh/id_ed25519_chunge`（私钥）与 `~/.ssh/config`：
   ```sshconfig
   Host chunge
       HostName 10.20.72.30
       Port 20260
       User ycg
       IdentityFile ~/.ssh/id_ed25519_chunge
   ```
   若私钥丢失，需在 chunge 的 `~/.ssh/authorized_keys` 中追加新公钥。
3. 安装 hdc 工具到 `D:\tools\hdc\toolchains\hdc.exe`，确认 `hdc list targets` 能看到 DAYU210 序列号 `c4010b545753432020f0e439a0bf6c00`。

### 3.2 chunge 环境

Python 版本锁定是硬约束（版本不匹配会直接导致导出失败）：

| 包 | 版本 | 说明 |
|---|---|---|
| Python | 3.10 | 系统自带 |
| torch | 2.6+cu124 | ONNX 导出与数值参考 |
| transformers | **5.12.1** | 4.51 无 `qwen3_omni_moe`，5.8 缺 `chunk_and_pad_features` |
| onnx | **1.16.2** | 新版无 `onnx.mapping`，rknn-toolkit2 会崩 |
| protobuf | **4.25.4** | 新版 descriptor API 不兼容 |
| rkllm-toolkit | 1.3.1 | RKLLM 基线转换 |
| rknn-toolkit2 | 2.3.2 | RKNN 导出/量化 |
| 视频与配音 | `opencv-python`、`Pillow`、`numpy`、`scipy`、`soundfile`、`av`、`imageio-ffmpeg`、`edge-tts` | 演示视频与配音重建 |

wheel 备份在 `~/edgein/packages/`。交叉编译器为 Debian gcc-11-aarch64-linux-gnu 解包到 `~/edgein/xtool`，编译命令模板见 `src/build_e4b.sh`（`GCC_EXEC_PREFIX=$X/usr/lib/gcc-cross/` + 显式 `-B`/`-isystem`）。中文字体 `~/edgein/fonts/msyh.ttc`（来自 Windows `C:\Windows\Fonts\msyh.ttc`）。

### 3.3 权重与板端资产

- 原始权重：ModelScope `EdgeInstant/EdgeIn-Omni-2B`（主分卷 `model-lm-0.safetensors` 4.2 GB、`model-v2m-audio.safetensors`，以及 `model-duplex.safetensors` 含 `talker.*` 364 / `codec.*` 333 / `state_head.*` 37 张量）。
- 已转换模型包：[v0.1-npu-models](https://github.com/yi-gua-ji/dayu210-edgein-npu/releases/tag/v0.1-npu-models)（8 个资产约 6.4 GB，含视觉三档、音频两档、Thinker W8A8 分卷、板端运行库与服务二进制）。
- 板端 `/data/local/tmp/rkllm-npu/` 关键目录：`e4b-runtime/`（96 个 W8A8 Thinker 子图）、`e84_talker/`（148 个 FP16 投影）、`e84_talker_fused/`（29 个融合 FP16）、`e84_talker_mix3/`（W8A8 混合推荐工作点）、`e84_talker_w8a8/`、`lib/`（显式 glibc loader + `librknnrt.so` 2.3.2）、`vision_256.rknn`、`edgein_codec_f1_hybrid.rknn`、`edgein_codec_f4_hybrid.rknn`、`edgein_codec_hybrid_L1.rknn`、`e84_pcm.wav`。
- 导出脚本与输入一一对应：`e4b_export.py` → `e4b-runtime/`；`e84_talker_fused_export.py` → `e84_talker_fused/`；`e86c_talker_w8a8_export.py` → `e84_talker_w8a8*`；`e89_codec_stream_export.py` → `edgein_codec_f{1,4}_*.rknn`；`e87_codec_hybrid.py` → `edgein_codec_hybrid_L1.rknn`；`e76_state_audio_export.py` → `state_audio.rknn`。

### 3.4 板端最小验证

```bash
# Windows：USB 连接后转发端口
D:\tools\hdc\toolchains\hdc.exe -t c4010b545753432020f0e439a0bf6c00 fport tcp:9000 tcp:9000

# 板端：显式解释器运行（/lib 只读，不改系统库）
cd /data/local/tmp/rkllm-npu
LD_LIBRARY_PATH=/data/local/tmp/rkllm-npu/lib \
  ./lib/ld-linux-aarch64.so.1 ./e4b/e4b_model ./e4b bench 256 256
```

原生语音最优工作点（RTF 0.939，需 `E84_WARMUP=1` 预热）：

```bash
E84_PREFIX_CACHE=1 E84_WARMUP=1 E810_THREAD=1 E810_FRAME_PAR=1 \
E810_CORE=0 E810_CODEC_CORE=1 E810_CODEC_CORE2=2 E89_CODEC_FRAMES=1 \
E89_CODEC_RKNN=/data/local/tmp/rkllm-npu/edgein_codec_f1_hybrid.rknn \
LD_LIBRARY_PATH=/data/local/tmp/rkllm-npu/lib \
./lib/ld-linux-aarch64.so.1 ./e810_framepar e84_talker_mix3 e84_feat6144.bin out_codes.bin
```

PC 侧实时双工：`python src/e76_pc_duplex.py --selftest` / `--tts`（详见 `docs/e7-6-streaming-decision.md`）。

## 4. 演示视频重建

仓库 `out/` 已有四段成片：

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `edgein_duplex_demo.mp4` | 语音全双工（无声，36 s） | `src/e812_demo_video.py` |
| `edgein_duplex_demo_voiced.mp4` | 上者 + 中文配音 | `src/e812_demo_audio.py` |
| `edgein_duplex_vision_demo.mp4` | 仿真摄像头画面 + 视觉全双工 + 配音 | `src/e813_vision_demo_video.py`、`src/e813_vision_demo_audio.py` |
| `edgein_iphone_duo_duplex_demo.mp4` | **Apple iPhone Duo 官方宣传片画面** + 围绕宣传片的全双工对话与配音 | `src/e814_iphone_duo_demo_video.py`、`src/e814_iphone_duo_demo_audio.py` |

E8.14 宣传片画面（版权归 Apple，不入库）在 chunge 上用官方 HLS 一次性重建：

```bash
FF=$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
BASE="https://www.apple.com.cn/105/media/cn/iphone-duo/2026/9305e4b9-72d9-4c05-9381-b572adadd5e5/films/product"
"$FF" -y -i "$BASE/iphone-duo-product-tpl-cn-2026_1280x720h_hvc_vid_segments/prog_index.m3u8" \
  -an -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p ~/edgein/assets/iphone_duo_promo.mp4
"$FF" -y -i "$BASE/iphone-duo-product-tpl-cn-2026_Main_Audio_aud_segments/prog_index.m3u8" \
  -vn -c:a aac -b:a 128k ~/edgein/assets/iphone_duo_promo_audio.m4a
cd ~/edgein && python3 src/e814_iphone_duo_demo_video.py && python3 src/e814_iphone_duo_demo_audio.py
```

配音默认用 `edge-tts`（男声 `zh-CN-YunxiNeural` 演真人、女声 `zh-CN-XiaoxiaoNeural` 演模型）；把真人录音放到 `~/edgein/audio/<key>.wav` 即可覆盖，脚本自动优先使用录音。E8.14 的 key 为 `d_u1`（0.4s，「这段视频里展示的是什么手机？」）、`d_u2`（14.0s 打断，「等一下，画面里现在展示的是什么？」）、`d_u3`（23.0s，「那它用的是什么芯片？」）；模型回答为 `d_m1`、`d_m2`、`d_m3`、`d_m4`。

## 5. 继续开发入口与已知坑

- **当前主线**：原生语音已达 RTF 0.939（<1），下一步是把视觉塔（761 ms/帧，当前仍是独立 RKNN + RKLLM 看屏问答链路）接入 E6/E7 隐藏态与常驻服务，并做视觉/声学/语音的 NPU 错峰调度；另可做真实连续语音语义打断验收、正常 prompt 文本生成质量验收、INT4 Decode 加速。
- **每次重启后必须移除 `/dev/rknpu` 符号链接**（`sh /data/local/tmp/rkllm-npu/e91_fix_rknpu.sh`，详见 `docs/e9-2-real-vision-loop.md`）：当前内核用 `CONFIG_ROCKCHIP_RKNPU_DRM_GEM`，没有 `/dev/rknpu` 字符设备；`init.rknpu.sh` 建的符号链接会让 `librknnrt.so` 走字符设备 ioctl `0xc0087200` 并全部 `ENOTTY`（`target 0xffffffff`）。删链接后自动走 DRM 路径，视觉塔 761.22 ms/帧。
- **RKNPU 0.9.8 静默数值损坏**：单核 `CORE_0` 仍约 0.1% 单字节大误差；降频 300/500/1000 MHz、三组 IO、三核心、三版 `librknnrt.so`（2.3.0/2.3.2/2.5.0）均复现，指向内核驱动/固件。用户接受该误差，性能优先。提交材料见 `docs/rockchip-issue-draft.md` 与 `artifacts/rk_repeat_L00_mlp_up_w8a8.rknn`。
- **多核分工约束**：同一 RKNN 上下文设 `CORE_0_1_2` 会 `failed to submit`；正确做法是每个上下文独占一核 + pthread 并行（Talker `CORE_0` ∥ 两路 Codec `CORE_1/CORE_2`）。同核多上下文并发会死锁，长运行偶发驱动挂起需进程级看门狗。
- **计时口径**：`E84_PROF` 数千次短区间计时叠加 RKNN 异步提交会高估耗时，稳态一律用无 profiling 的 8/16 帧墙钟差分；首帧 prefix 额外约 234 ms 不能计入边际成本。
- **RKNN 量化**：`rk3588` 实际只支持 `w8a8`（`w8a16`/`w4a16` 被拒）；Codec 全 W8A8 cos 0.895 不可用，auto-hybrid 542 ms / cos 0.98685；声学 W8A8 工作点翻转，默认 FP16。
