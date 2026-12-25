# E7.5：真实声学前端 → StateHead → DecisionHead 语义决策闭环

日期：2026-12-25
基线：GitHub `d7ddaa9`

## 结论

**打通了从真实语音 mel 特征到语义决策动作的完整离线闭环**，并板端验证了 C 决策头与提前输出：

1. 发现本地 `model/model-duplex.safetensors`（507,953,876 B，此前未同步到 chunge）包含完整 `state_head.*`（37 个张量）与 `talker.*`（359 个张量），纠正了此前「发布包不含声学头/Talker 权重」的判断；已同步到 chunge `bf16/`。
2. 真实音频：`mel_voice0.bin`（206,336 B float32 = 128 mel bands × 403 frames）与 `audio_config.num_mel_bins=128` 匹配，经 `Qwen3OmniMoeAudioEncoder`（397 tensors）+ `AudioProjector`（7 tensors）得到 8×6 = 48 个 2048 维 audio vectors（norm 29.19）。
3. `StateHead`（37 tensors，`strict=True` 加载）输出真实声学读数：`probs6 = [silence 0.4198, speaking 0.0480, end_of_turn 0.3217, backchannel 0.0138, interrupt 0.0095, noise_echo 0.1872]`，`backchannel=0.0018`，`english=0.1876`；`endpoint=0.7415 ≥ 0.5`（静音/句尾）。
4. 真实声学状态 + E6 隐藏态 → `DecisionHead`：playback=0 `probs=[0.232890, 0.318202, 0.448908]`、playback=1 `[0.220794, 0.218116, 0.561091]`，均判 `ignore`；C 实现与 PyTorch 逐位一致（logits maxdiff < 1e-6）。
5. 板端 `e5_autoregressive` 新增 `E7_DEC_STATE_FILE` 加载真实 10 维状态，实测决策延迟 **92.6～103.5 ms**、token 序列与基线一致（`198→220→7061→220`），并随隐藏态动态输出 `ignore`/`answer`。

## 一、链路与实现

```text
mel_voice0.bin (128×403 f32)
  → Qwen3OmniMoeAudioEncoder (8 chunks × 50 frames) → AudioProjector
  → 48 × 2048 audio vectors
  → StateHead (2-layer Transformer, d=256, classes=8)
  → 6 probs + backchannel + english  (acoustic_width=8)
  → DecisionHead (state + E6 hidden[8,10,12] × 3 captures)
  → action ∈ {answer, listen, ignore} / {yield, continue, ignore}
```

- `src/e75_acoustic_decision.py`：CPU 端到端参考，严格加载三套权重并导出 `e75_state.bin`（10 float32）；
- `src/e5_autoregressive.c`：`E7_DEC_STATE_FILE=<path>` 覆盖合成声学状态，默认仍保留中性合成值；
- `src/e73_decision.h`：C 决策头，与 PyTorch 对齐。

## 二、对照数据

| 项目 | PyTorch | C / 板端 |
|---|---|---|
| `position_features` maxdiff | — | 9.54e-6 |
| playback=0 logits | `[-0.248098, 0.121336, 0.528659]` | `[-0.248098, 0.121336, 0.528658]` |
| playback=1 logits | `[-0.047438, -0.058223, 0.776784]` | `[-0.047438, -0.058223, 0.776783]` |
| playback=0 probs | `[0.232890, 0.318202, 0.448908]` | 一致 |
| 决策（真实声学状态） | `ignore` / `ignore` | 板端 `ignore` / `answer` 动态切换 |

## 三、限制与下一步

- 当前为离线单帧验证：mel 为预提取文件而非实时麦克风流；`E7.4` 的 3 个时间点由相邻 token 隐藏态近似，真实 `candidate_hidden` 的 suffix / last_audio / first_audio 需接入 `TurnDetector` 与 `MicrophoneRing` 时间窗；
- `StateHead` 在 CPU 上每帧耗时较长，实时全双工需把 audio_tower 与 StateHead 部署到 NPU（或独立加速线程）；
- `model-duplex.safetensors` 同时含完整 `talker.*` 与 `codec.*`，为 E8 原生 Talker + Codec 提供了权重基础。
