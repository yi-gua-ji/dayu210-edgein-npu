# DAYU210 端侧多模态 NPU 助手

在 **DAYU210（RK3588S，OpenHarmony HiHopeOS）** 开发板上，用开源工具链（RKLLM + RKNN）把
**EdgeIn-Omni-2B** 的 Thinker（文本）、视觉编码器、音频编码器全部跑上 NPU，
实现看屏问答、语音理解与 KV 上下文复用，并配有 PC 图形控制台。

> EdgeIn-Omni-2B：[EdgeInstant/EdgeIn-Omni-2B](https://github.com/EdgeInstant/EdgeIn-Omni-2B)
> 官方 RK3588 定制运行时不开源，本仓库是完全基于公开工具链的自研实现。

## 实测性能（RK3588S，板上）

| 能力 | 实测 |
|---|---:|
| Thinker 文本推理（W8A8, 3 NPU core） | Prefill 62.3 tok/s / Generate 9.4 tok/s |
| 视觉编码 256×256（64 token） | **538 ms**（三核 NPU） |
| 视觉编码 384×384（144 token） | 1430 ms（三核比默认 -30%） |
| 带图首轮问答（256） | ≈ 2.5 s |
| **同画面纯文本追问（KV 复用）** | **≈ 0.7 s** |
| 画面变化 → 重建上下文 | 自动检测 + 重编码 |
| 音频编码 10 s 语音（130 token） | **591 ms** |
| 语音理解端到端（"中国的首都是哪里？"） | 正确回答"中国的首都是北京" |
| 内存占用 | 峰值约 5.5 GB / 8 GB |

## 架构

```
PC 图形界面 (tkinter) ──USB(hdc fport:9000)──> 板端 TCP 服务 (vision_llm_server)
                                                ├── 视觉 RKNN (fp16, 3核)
                                                ├── 音频 RKNN (fp16, 3核)
                                                └── Thinker RKLLM (W8A8, 4096 ctx)

画面状态机：LOAD 置 dirty → ASK 时若 dirty 则清 KV + 重编码 + 重 prefill
            画面未变且已 prefill → 纯文本追加（0.7s 快路径）
```

多模态输入经 `RKLLM_INPUT_MULTIMODAL` 注入 embedding（视觉/音频编码器独立转 RKNN，
Thinker 的 mrope 位置编码由 RKLLM 运行时内部处理）。

## 目录结构

```
src/   转换与部署全链路脚本（C++ 板端程序 + Python 转换/校验/测试）
gui/   PC 图形控制台（tkinter）
deploy/start_all.ps1  一键启动（板服务 + 端口转发 + 界面）
```

| 文件 | 作用 |
|---|---|
| `src/extract_thinker.py` | 从 BF16 权重抽出纯文本 Qwen3.5（重映射 + lm_head 复制） |
| `src/convert_rk3588.py` | rkllm-toolkit 1.3.1 转 W8A8（data_quant 校准） |
| `src/export_vision_onnx.py` | 视觉塔独立导出 ONNX（支持 VSIZE 环境变量切分辨率） |
| `src/convert_vision_rknn.py` / `validate_vision_rknn.py` | 视觉 RKNN 转换 + 模拟器数值校验 |
| `src/export_audio_onnx.py` | 音频塔+投影层导出（固定 10s 窗口，分块元数据常量化） |
| `src/convert_audio_rknn.py` | 音频 RKNN 转换 + 校验 |
| `src/vision_llm_server.cpp` | 板端 TCP 常驻服务（双 RKNN + RKLLM，行协议） |
| `src/vision_llm_demo.cpp` | 单机演示版（脚本驱动，便于基准测试） |
| `src/hidden_probe.cpp` | RKLLM 隐藏层接口探针（P0 结论的实证工具） |
| `src/gen_calib.py` / `quant_vision_int8.py` | INT8 量化实验（结论：不可用，见下） |
| `gui/dayu210_gui.py` | PC 控制台：选图/提问/追问/语音测试/清上下文 |
| `deploy/start_all.ps1` | 一键：检查 hdc → 启动板服务 → fport → 界面 |

## 复现步骤

### 1. 模型转换（WSL，需 CUDA GPU）

```bash
# 下载 BF16 权重（ModelScope + aria2）
aria2c -x16 -o model-lm-0.safetensors \
  "https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B/resolve/master/model-lm-0.safetensors"
aria2c -x16 -o model-v2m-audio.safetensors \
  "https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B/resolve/master/model-v2m-audio.safetensors"
# 同时下载 config.json / tokenizer 等（勿漏 image_processor/preprocessor_config.json 子目录）

# Thinker → RKLLM W8A8
python src/extract_thinker.py        # 产出 qwen3.5 纯文本 HF 模型
python src/convert_rk3588.py         # 产出 2.8GB model.rkllm

# 视觉塔 → RKNN fp16
VSIZE=384 python src/export_vision_onnx.py
VSIZE=384 rknn-python src/convert_vision_rknn.py
VSIZE=256 python src/export_vision_onnx.py   # 256 快档

# 音频塔 → RKNN fp16
python src/export_audio_onnx.py
rknn-python src/convert_audio_rknn.py
```

### 2. 板端部署

所有 `*.rknn` / `model.rkllm` / `vision_llm_server` / glibc 运行库（gcc-aarch64-linux-gnu
的 ld-linux + libgomp 等 12 个 so）推到 `/data/local/tmp/rkllm-npu/`，
用显式 loader 启动（musl 系统免改 `/lib`）：

```
./lib/ld-linux-aarch64.so.1 --library-path ./lib ./vision_llm_server \
    vision_256.rknn model.rkllm 9000 audio.rknn
```

### 3. PC 界面

```
deploy/start_all.ps1   # 或双击 启动助手界面.bat
```

## 关键结论 / 踩坑记录

- **视觉 INT8 量化不可用**：normal 与 kl_divergence 两种算法、分布内校准样本，
  cosine 仅 0.24–0.38（fp16 为 0.999）——普通 INT8 对该 ViT 是毁灭性破坏，
  这也是官方 demo 视觉模型用 fp16 的原因。
- **RKLLM 隐藏层接口限制**（`hidden_probe.cpp` 板上实证）：
  EdgeIn 的语义全双工决策头需要 Thinker 第 [8,10,12] 层隐藏态逐 token 读取，
  RKLLM 1.3.1 公开 API 只能取 prompt 的最后一层（1 次回调、无层选择参数）。
  同类问题也影响原生 Talker（config 显示其消费 Thinker 第 [0,16,24] 层拼接特征）。
- 多模态轮次间 KV 前缀复用不生效（视觉 token 不参与前缀匹配）；
  正确架构是"一次图像 prefill + 多轮纯文本追加"（0.7s）。
- 视觉处理器 min_pixels=65536：192×192 以下会被放大到 256，不存在更小的真实档位。
- 导出坑：torch 2.6 ONNX 符号器不支持 SDPA `enable_gqa`（导出期 monkeypatch 展开）；
  音频分块 `pad_sequence` 不可 trace（元数据常量化 + 从输入 reshape 构造 padded，
  否则整图被常量折叠）；processor 返回 1003 mel 帧而有效帧是 `mask.sum()`=1000。

## 环境依赖

- 板端：OpenHarmony + RKNPU driver 0.9.8；librknnrt 2.3.2（Gitee rknn-llm v1.2.3 demo 自带）
- PC：hdc（USB）、Python 3.11 + tkinter、gh/git
- 转换：rkllm-toolkit 1.3.1（需 CUDA，bfloat16 加载）、rknn-toolkit2 2.3.2、torch 2.6、transformers 5.x
