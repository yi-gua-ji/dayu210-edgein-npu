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

## 三、仍待实现（E7.6 后续）

1. **实时麦克风环形缓冲 + 流式帧输入**：PC 侧 16 kHz 采集 → `MicrophoneRing`（`frame_ms=160`, `state_frames=24`, 窗口 3.84 s）→ 增量 Mel → 板端 NPU 编码；
2. **真实三个时间点隐藏态**：替换当前相邻 token 近似，按 `candidate_hidden` 的 suffix / last_audio / first_audio 语义在层 8/10/12 采集；
3. **PC TTS 播放状态协议**：`PLAYBACK_START` / `PLAYBACK_STOP` / `PLAYBACK_PROGRESS` → `E7_DEC_PLAYBACK`，验证语义打断与回声抑制；
4. **声学前端加速**：343 ms 编码压到 ≤150 ms 以支持 500 ms 更新周期。

## 四、代码与产物

- `src/e76_state_audio_export.py`、`src/e76_state_audio_probe.c`、`src/e76_state_head_export.py`、`src/e76_state_head.c`；
- `src/e5_autoregressive.c`：`E7_DEC_PLAYBACK`、`E7_DEC_STATE_FILE`；
- 模型：`~/edgein/out/edgein_state_audio_rk3588.rknn`（744 MB，FP16）；权重：`e76_state_weights/`（37 个裸 bin，11 MB）。
