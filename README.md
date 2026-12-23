# DAYU210 端侧多模态 NPU 助手（半成品，持续开发中）

在 **DAYU210（RK3588S，OpenHarmony HiHopeOS）** 开发板上，用开源工具链（RKLLM + RKNN）把
**EdgeIn-Omni-2B** 的 Thinker（文本）、视觉编码器、音频编码器全部跑上 NPU，
配合 PC 外设（屏幕 / 麦克风 / 扬声器），实现**看屏问答 + 语音问答 + 图音联合推理 + 中文语音朗读**的端侧多模态助手。

> EdgeIn-Omni-2B：[EdgeInstant/EdgeIn-Omni-2B](https://github.com/EdgeInstant/EdgeIn-Omni-2B)
> 官方 RK3588 定制运行时不开源，本仓库是完全基于公开工具链的自研实现。

---

## 一、当前状态

### ✅ 已完成（板上实测验证）

| 能力 | 实测数据 |
|---|---|
| Thinker 文本推理（W8A8，3 NPU 核，4096 ctx） | Prefill 70 tok/s / Generate 9.4 tok/s |
| 视觉理解 256 / 384 / **512**×512 三档（fp16） | 512 档：1024 patch → 256 token，编码 3.05s |
| 音频理解（fp16，窗口可选 10s/4s） | 编码 597ms；4s 窗口仅 52 token（10s 为 130） |
| **图音联合推理（JOINT）** | 一条请求同时注入图像+语音，RKLLM 1.3.1 双模态 ✓ |
| **视觉 KV 复用** | 同画面追问 prefill 336→80 token（省 3.4s）；纯文本追问 0.7s |
| 画面变化自动重建 | LOAD 置 dirty → 重编码 + 重 prefill，无需手动清上下文 |
| **图音联合 5 轮回归** | 修复 mel 布局后 5/5 通过（视觉/语音分别判定、CLEAR 隔离），详见 docs/kv-regression-result.txt |
| **PC 端 TTS 朗读（流式分句）** | Windows SAPI 中文（Huihui）离线合成；板端逐 token 流式输出，PC 按句边界即时投递朗读，首句打断旧回答、同回答后续句排队 |
| **实时屏幕流 + 视觉 KV 提前预热** | 64×36 缩略图变化检测（阈值 6、去抖 5s）自动 LOAD + `PREFILL` 1-token 预热；用户开口前视觉 KV 已就绪，音频提问端到端 **3.2s**（首轮联合原 ~10s） |
| **免按键 VAD 语音监听** | 20ms 帧能量 + 过零率 + 自适应噪声基底，检测开口自动录音提问；TTS 朗读期间麦克风门控防自激，按住说话可打断朗读 |
| **PC 麦克风输入** | 按住说话 → PC 端 mel（与官方 RunningWhisper 逐位一致，cosine=1.0）→ 板端回答 → 朗读 |
| 精确计时 | RKLLMResult.perf 分离 prefill/生成耗时与内存；RKNN 逐算子 perf 报告 |
| 多设备 hdc | 自动识别 DAYU210 序列号（`-t`），多板共存可用 |

**当前整体体验**：带图首答 ~7s（512 档） / 画面不变追问 1.6s / 纯文本追问 0.7s；语音提问自动朗读回答。

### 🚧 未完成（按优先级）

| 任务 | 预期收益 | 说明 |
|---|---|---|
| ~~P0 NPU 死锁专项压测~~ | 已定位未根治 | 四路压测定位两条触发路径（KV 已有历史→视觉重编码），v1/v2/v3 服务端缓解均无效，定性为 RKLLM 1.3.1 + RKNPU 0.9.8 驱动级问题；详见 docs/npu-stress-result.txt |
| ~~P0 GQA 展开优化~~ | — | **已核查取消**：视觉塔原生即标准 MHA（Q/K/V 各 16 头，QKV 权重 [3072,1024] 原始即如此），不存在 GQA 展开；详见 docs/gqa-analysis.md |
| ~~P0 KV 复用多轮语义回归~~ | — | **已完成**：修复 mel 布局后 5/5 通过 |
| ~~P1 流式分句朗读~~ | — | **已完成**（见已完成表，commit a69bc88） |
| ~~P1 实时屏幕流输入~~ | — | **已完成**（见已完成表，commit 45ff797；只用 LOAD 不叠加 CLEAR 规避死锁） |
| ~~P1 VAD 自动监听~~ | — | **已完成**（commit 6033524）：免按住说话；真正的「开口打断朗读」待 AEC 后实现，当前用 TTS 门控 + 按住说话打断 |
| P2 视觉混合量化（INT8 matmul + FP16 敏感层） | 编码 3.1s → 1.8~2.2s | 自动混合量化已探明不可用（RKNN 2.3.2 `hybrid_proposal` 要求 expand batch，本模型无 batch 维）；全 INT8 cosine 0.242；手工 QDQ 暂缓，详见 docs/hybrid-quant-probe.md |
| P2 2s 音频窗口 | 音频 prefill 再省 ~0.4s | 4s 纯音频回答已约 2.6s，边际收益低，暂缓 |
| P2 视觉 Token 压缩 | prefill 线性下降 | 需精度验证（位置编码/OCR） |
| P3 自研推理引擎 / 原生 Talker | 长期突破原生全双工限制 | **被 RKLLM 隐藏层接口阻塞**（见结论），需 MNN RK3588 后端或自研执行层，数周级 |

**路线依据**：当前纯音频回答已约 2.6s。结合流式朗读、提前视觉编码、KV 复用与语音打断，即使底层推理速度不变，端到端体验也能明显改善；先做交互体验（P1），再动模型量化与窗口（P2）。
**P1 建议顺序**：流式分句朗读（纯 PC 侧改动）→ 实时屏幕流（提前视觉编码）→ VAD + 打断（需先解决 AEC 与 P0 稳定性）。

**性能瓶颈已定位**（详见 [docs/performance-analysis.md](docs/performance-analysis.md)）：
LLM prefill 占 60%（RKLLM kernel 固定吞吐）、视觉 Attention 占编码 47%（exSDPAttention，全局注意力平方增长）；
CPU 回退仅 0.96%、频率/带宽余量均非瓶颈（已用定频实验排除）。

---

## 二、架构

```
┌───────────────────── Windows PC ─────────────────────┐
│  GUI (tkinter): 选图/框选/提问/🎤按住说话/🔊TTS朗读     │
│  屏幕采集 · 麦克风(sounddevice 16k) · 扬声器(SAPI)     │
│  纯 numpy 预处理: vision_input.py / mel_pc.py         │
└──────────────USB hdc fport tcp:9000──────────────────┘
                        ↓
┌────────────── DAYU210 · vision_llm_server ────────────┐
│  视觉 RKNN fp16 (256/384/512)   音频 RKNN fp16 (10s/4s)│
│  Thinker RKLLM W8A8 (4096 ctx)                        │
│  协议: LOAD/ASK/FOLLOW/AUDIO/JOINT/CLEAR + PERF 行     │
│  KV 状态机: dirty 重编码重 prefill / 未变仅追加         │
└───────────────────────────────────────────────────────┘
```

- 多模态注入：`RKLLM_INPUT_MULTIMODAL` 同时携带 image_embed 与 audio_embed；
- JOINT 命令在画面已在 KV 时自动降级为纯音频轮（避免重复提交 256 视觉 token）；
- READY 行自描述规格（patch 数 / token 数 / 分辨率 / 音频窗口），PC 端动态适配，换档零代码改动。

---

## 三、仓库结构（仅必要文件）

```
gui/    PC 控制台
  dayu210_gui.py      界面：选图/框选/提问/追问/语音测试/🎤麦克风/🔊TTS/多设备 hdc
  vision_input.py     图像 → 像素 bin（纯 numpy，参数化分辨率）
  mel_pc.py           语音 → mel 特征（官方 RunningWhisper 的 numpy 移植，逐位一致）
  mel_fb.npy          128×201 mel 滤波器组（从官方 processor 导出）
src/    转换与板端程序
  extract_thinker.py       从 BF16 权重抽纯文本 Qwen3.5（重映射 + lm_head 复制）
  convert_rk3588.py        rkllm-toolkit 1.3.1 转 W8A8
  export_vision_onnx.py    视觉塔导出 ONNX（VSIZE=256/384/512 任意档）
  convert_vision_rknn.py   视觉 RKNN 转换 + 模拟器校验
  export_audio_onnx.py     音频塔+投影导出（WSIZE=10/4/2 任意窗口）
  convert_audio_rknn.py    音频 RKNN 转换 + 校验
  vision_llm_server.cpp    板端 TCP 常驻服务（双 RKNN + RKLLM + PERF + JOINT/KV 复用）
  vision_llm_demo.cpp      单机演示/基准版
  hidden_probe.cpp         RKLLM 隐藏层接口探针（全双工阻塞点的实证工具）
  quant_vision_int8.py     全 INT8 实验（结论：不可用，保留复现）
  gen_calib.py             INT8 校准集生成
  test_client.py 等        端到端测试客户端（视觉/语音/联合/基准）
deploy/
  start_all.ps1            一键启动（多设备 hdc 检测 → 板服务 → fport → 界面）
docs/
  performance-analysis.md  性能分析报告（逐算子数据、瓶颈结论、路线图）
  vision512-perf.txt       板端逐算子原始报告
```

---

## 四、复现步骤

### 0. 快速开始（推荐：直接下载预转换模型）

无需跑转换链，[Releases · v0.1-npu-models](https://github.com/yi-gua-ji/dayu210-edgein-npu/releases/tag/v0.1-npu-models)
提供全部预转换产物：视觉三档 rknn、音频 10s/4s rknn、Thinker model.rkllm（分两卷，`copy /b` 合并）、
板端运行库与服务二进制（runtime.zip）。部署与启动命令见 Release 说明。

### 1. 转换环境（在任意 Linux x86 服务器；推荐 RTX 4090 级 GPU）

```
Python 3.10
torch 2.6+cu124          # CUDA 仅 rkllm bf16 加载需要
transformers == 5.12.1   # 必须此版：qwen3_omni_moe + chunk_and_pad_features
onnx == 1.16.2           # >1.16 无 onnx.mapping，rknn-toolkit2 会崩
protobuf == 4.25.4       # >4.x 的 descriptor API 不兼容
rkllm-toolkit == 1.3.1   # airockchip/rknn-llm release-v1.3.1
rknn-toolkit2 == 2.3.2   # 必须与板上 librknnrt 2.3.2 同版本
opencv-python-headless / psutil / ruamel.yaml / onnxoptimizer / safetensors / pillow
```

权重下载（ModelScope）：
```bash
aria2c -x16 -o model-lm-0.safetensors "https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B/resolve/master/model-lm-0.safetensors"
aria2c -x16 -o model-v2m-audio.safetensors "https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B/resolve/master/model-v2m-audio.safetensors"
# 勿漏 config.json / tokenizer.json / image_processor/ / preprocessor_config.json
```

```bash
# Thinker → RKLLM W8A8
python src/extract_thinker.py
python src/convert_rk3588.py          # 产出 2.8GB model.rkllm

# 视觉塔 → RKNN fp16（VSIZE 任意档）
SRC=<bf16目录> VSIZE=512 python src/export_vision_onnx.py
SRC=<bf16目录> VSIZE=512 python src/convert_vision_rknn.py

# 音频塔 → RKNN fp16（WSIZE 秒，板上 4s 档：52 token）
SRC=<bf16目录> WSIZE=4 python src/export_audio_onnx.py
SRC=<bf16目录> WSIZE=4 python src/convert_audio_rknn.py
```

### 2. 板端部署

所有 `*.rknn` / `model.rkllm` / `vision_llm_server`（aarch64 交叉编译，
Ubuntu 交叉包 `g++-11-aarch64-linux-gnu` 等 11 个 deb 解包 + `GCC_EXEC_PREFIX` 重定位即可，
见 src/ 同目录的编译参数）与 glibc 运行库（ld-linux + libgomp 等）推到
`/data/local/tmp/rkllm-npu/`，用显式 loader 启动（musl 系统免改 /lib）：

```
./lib/ld-linux-aarch64.so.1 --library-path ./lib ./vision_llm_server \
    vision_512.rknn model.rkllm 9000 audio4.rknn
```

### 3. PC 界面

```
deploy/start_all.ps1   # 或双击 启动助手界面.bat
```

依赖：hdc（USB）、Python 3.11 + tkinter + pywin32 + sounddevice + numpy。

---

## 五、关键结论 / 踩坑记录

- **视觉全 INT8 量化不可用**：normal 与 kl_divergence 两种算法、分布内校准样本，
  cosine 仅 0.24–0.38（fp16 为 0.999）——普通 INT8 对该 ViT 是毁灭性破坏。
  逐算子分析显示瓶颈在 fp16 吞吐与低 MAC 利用率（12–42%），混合量化是正解。
- **RKLLM 隐藏层接口限制**（`hidden_probe.cpp` 板上实证）：语义全双工决策头需要
  Thinker 第 [8,10,12] 层隐藏态逐 token 读取，RKLLM 1.3.1 公开 API 只能取 prompt
  最后一层；原生 Talker（消费 [0,16,24] 层拼接特征）同样被阻塞。这是"要不要
  自研/MNN 引擎"的分水岭。
- **RKLLM prefill 吞吐固定**（~70 tok/s，实测 NPU 算力利用率约 5%）：减少 prefill
  token 数（KV 复用 / 短窗口 / 低档位）比换硬件更有效。
- 导出坑：torch 2.6+ ONNX 符号器不支持 SDPA `enable_gqa`，导出脚本留有 monkeypatch 兼容路径；
  但经原始权重核查，视觉塔原生即标准 MHA（Q/K/V 各 16 头），该补丁在视觉模型上未触发，
  不存在 KV 展开开销（详见 docs/gqa-analysis.md）；音频分块 `pad_sequence` 不可 trace
  （元数据常量化）；processor 返回的 mel 帧数 = 有效帧 + 3（center padding）。
- 板端坑：多设备 hdc 必须 `-t <序列号>`；板服务重启必须先杀旧进程（否则 rknn_init
  因内存不足失败）；hdc shell 后台进程必须 `</dev/null`。

---

## 六、已知边界

- 官方 20GB 内存 / 定制引擎的完整全双工体验，本方案**未复现**，也暂无路径——
  需要能读中间隐藏态的自研执行层（MNN RK3588 后端是候选）。
- 图音联合的多轮长对话语义正确性待回归测试加固。
- 音频模型是固定窗口（非流式）：说话受窗口上限约束，说完整句才提交。
