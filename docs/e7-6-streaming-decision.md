# E7.6：板端声学状态实时更新与语义决策全链路

日期：2026-12-25
基线：GitHub `74e1cc6`

## 结论

**打通了板端从真实 mel 到语义决策动作的完整链路，不再依赖 PC 计算 StateHead 后传文件**：

```text
mel_voice0.bin (128×400 f32)
  → NPU edgein_state_audio_rk3588.rknn (343.47 ms, cos=0.999830) → 48×2048 FP16
  → C StateHead (37 tensors, 与 PyTorch 逐位一致) → 10 维声学状态
  → C DecisionHead (第 12 层, 93~103 ms) → answer / listen / ignore
```

1. **确认 52 vs 48 不能复用 `audio4.rknn`**：旧 `audio4.rknn`（及 `edgein_audio_4s.onnx`）走标准 `chunk_and_pad_features` + `cu_seqlens=n_window_infer=800`，输出 52×2048；`StateHead` 走 `components.py._encode_state_audio` 的 8×50 frames、`cu_seqlens=[0,48]`、`valid_indices=arange(48)`，输出 48×2048。两者分块与注意力窗口定义不同，不能简单截取 4 个 token。
2. **导出专用 48-token 声学子图**：`src/e76_state_audio_export.py` 生成 `edgein_state_audio.onnx`（ONNX vs PyTorch cos=1.000001）与 `edgein_state_audio_rk3588.rknn`（RKNN 模拟器 vs ONNX cos=0.999985）。板端实测 `in=[1,128,400] FP16`、`out=[48,2048] FP16`、中位 **343.47 ms**，与 ONNX 参考 **cos=0.999830**（FP16 量化）。
3. **StateHead C 实现**：`src/e76_state_head.c` 严格加载 37 个权重，与 PyTorch 逐位一致（`probs6=[0.4198,0.0480,0.3217,0.0138,0.0095,0.1872]`, `backchannel=0.0018`, `english=0.1876`）。板端从 NPU FP16 输出计算得 `[0.4326,0.0477,0.3102,0.0139,0.0095,0.1861]`，差异来自 FP16 量化。
4. **`playback` 状态接入**：`src/e5_autoregressive.c` 新增 `E7_DEC_PLAYBACK=0|1`，播放态下决策概率分布显著变化（step 0 `yield=0.3590` vs 非播放 `listen=0.2922`）。

## 一、板端全链路实测（CORE_0 单核）

| 阶段 | 结果 |
|---|---|
| NPU `state_audio.rknn` | 48×2048，343.47 ms，cos=0.999830 vs ONNX |
| C StateHead | `probs6=[0.4326,0.0477,0.3102,0.0139,0.0095,0.1861]`、`bc=0.0018`、`en=0.1883` |
| C DecisionHead playback=0 | 93.1～103.3 ms，`ignore` / `answer` 动态切换 |
| C DecisionHead playback=1 | 97.9～120.4 ms，`ignore` / `answer` 动态切换 |
| token 序列 | `198→220→7061→220`，与基线完全一致 |

## 二、实时性预算（343 ms/帧声学编码）

| 状态更新周期 | 编码占比 | 可持续性 |
|---:|---:|---|
| 1000 ms | 34% | 可持续 |
| 500 ms | 69% | 勉强，需与 Thinker 优先级调度 |
| 250 ms | 137% | 不可持续 |

优化方向：短窗口声学编码、增量 Mel 提取、历史特征缓存、声学编码与 Thinker 的 NPU 争用调度。

## 三、E7.6 PC 侧实时流与板端常驻服务（已完成联调）

- `src/e76_pc_duplex.py`（PC）：`MicrophoneRing`（16 kHz / 160 ms / 24 帧状态窗 / 96 帧容量）、Whisper 兼容增量 Mel（`scipy` + numpy，无需 librosa/torchaudio）、`DuplexClient` TCP 协议；`--selftest` 与官方 `WhisperFeatureExtractor` **cos=0.9999707**；支持 `--simulate` 与 `--live`（`sounddevice` 实时麦克风）。
- `src/e76_duplex_server.c`（板端常驻 TCP 9000，经 `hdc fport tcp:9000 tcp:9000` 转发）：复用 `e76_state_head.c` 的 StateHead 与 `e73_decision.h` 的 DecisionHead，协议：
  - `AUDIO <nbytes>\n<400×128 f32 mel>` → `STATE <8 floats>`（NPU 48 向量 → C StateHead）
  - `PLAYBACK_START` / `PLAYBACK_STOP` → `PLAYBACK <0|1>`
  - `DECIDE` → `DECISION <action> <p0>,<p1>,<p2>`
- **真实三时间点隐藏态采集**：服务端按声学 `speaking` 概率（`pr[1]+pr[3]+pr[4] ≥ 0.3`）驱动候选位置——`suffix` 为当前步、`last_audio` 为最近发声步、`first_audio` 为当前语音段起点，从 E6 隐藏态流按层 `[8,10,12]` 采集，替代相邻 token 近似；并接入 `minimum_answer=0.548` 与 `playing` 分支。
- **端到端 4 轮联调结果**（`--simulate`，PC → hdc fport → 板端）：

| 轮次 | 声学概率前 3 项 (silence/speaking/end) | playback | DECISION |
|---:|---|---:|---|
| 0 | 0.780 / 0.015 / 0.160 | 0 | `ignore` [0.312, 0.280, 0.409] |
| 1 | 0.790 / 0.015 / 0.148 | 0 | `ignore` [0.322, 0.310, 0.368] |
| 2 | 0.781 / 0.015 / 0.157 | 1 | `ignore` [0.343, 0.298, 0.359] |
| 3 | 0.887 / 0.011 / 0.011 | 1 | `answer` [0.523, 0.258, 0.219] |

## 四、隐藏态实时流、W8A8 加速与 TTS 联动

1. **隐藏态实时流接入常驻服务**：`e5_autoregressive.c` 新增 `E7_HIDDEN_HOST`/`E7_HIDDEN_PORT`，每步把 6 层隐藏态（48 KB）以 `HIDDEN <nbytes>` 发给 `e76_duplex_server`；服务端写入 `feat_stream` 环形槽并按声学 `speaking` 段更新 `suffix / last_audio / first_audio`。板端实测 3 步推理，服务端日志确认收到 `HIDDEN slot=0/1/2`。**三时间点不再来自 `e6_feat.bin` 回放**。
2. **声学前端 W8A8 加速**：`src/e76_state_audio_quant.py` 用 24 个真实 mel 变体 `.npy` 校准集量化出 `edgein_state_audio_w8a8.rknn`（379 MB）。板端实测 **119.47 ms**（FP16 343.47 ms 的 **2.88×**，达成 ≤150 ms / 500 ms 周期目标），ONNX cosine 0.9555，下游 C StateHead 概率 `[0.4336,0.0463,0.3385,...]` 与 FP16 `[0.4326,0.0477,0.3102,...]` 接近，决策序列一致。但常驻服务在 `since_bc=0` 工作点下 W8A8 声学状态发生翻转（如 noise_echo 0.98），**故默认仍使用 FP16 稳定版，W8A8 需改进校准/保留 FP16 IO 后再启用**。
3. **PC TTS 联动**：`e76_pc_duplex.py --tts` 通过 `win32com.client.Dispatch("SAPI.SpVoice")` 实现 `answer → PLAYBACK_START + Speak(async)`、`yield → Speak("", 2) 打断 + PLAYBACK_STOP`。5 轮联调通信与 SAPI 初始化正常（当前测试输入下决策均为 `ignore`，未触发播放）。

## 五、重要发现与剩余工作

- **StateHead 输入语义偏差（需修正）**：官方 `components.py._classify_state` 将 `align(vectors)` 嵌入 `input_ids` 后经 Thinker 前 `llm_layers=8` 层，取 `output[:, -slots:]` 作为 `state_head` 输入；当前 E7.5/E7.6 直接把 `align(vectors)` 喂给 `StateHead`。C 实现与 PyTorch 逐位一致，但相对官方缺少 Thinker 前 8 层，声学概率非官方语义。**后续需导出 Thinker 前 8 层 48-token 子图并替换 `state_audio.rknn` 输出接口**。
- **声学前端进一步加速**：FP16 343 ms 需压到 ≤150 ms 且保持状态稳定（可尝试混合量化或 FP16 IO + W8A8 权重）；
- **实时麦克风回声抑制**：播放期间麦克风会采到扬声器回声，需 playback-aware 阈值；
- 持续跟进 RKNPU 数值漂移（E7.1.1）。

## 六、代码与产物

- `src/e76_state_audio_export.py`、`src/e76_state_audio_probe.c`、`src/e76_state_head_export.py`、`src/e76_state_head.c`；
- `src/e5_autoregressive.c`：`E7_DEC_PLAYBACK`、`E7_DEC_STATE_FILE`；
- 模型：`~/edgein/out/edgein_state_audio_rk3588.rknn`（744 MB，FP16）；权重：`e76_state_weights/`（37 个裸 bin，11 MB）。
